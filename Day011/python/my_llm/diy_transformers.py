import os
import torch
from torch import nn
# from Day011.python.transformer.diy_rope import *
from torch.nn import functional as F
from transformers import PreTrainedModel, PretrainedConfig, AutoConfig, GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.auto import modeling_auto

def precompute_freqs_cis(dim,end,theta=50000.0,device="cpu"):#生成位置向量列表,设置单位角度
    freqs = 1.0/(theta ** (torch.arange(0,dim,2,device=device)[:(dim//2)].float()/dim))#对50000按步长开方的倒数,每个向量两两一组(dim=32,32/2=16),公式中的dim可以不分两组不取步长2,dim改为16与查询向量形状匹配
    t = torch.arange(end,device=device)#对应token数创建对应数量的旋转编码
    freqs = torch.outer(t,freqs).float()#求外积，20个token,16组向量，按不同token的下标t编码角度成倍偏转
    freqs_cis=torch.polar(torch.ones_like(freqs),freqs)#创建模为1的极坐标,横轴为实数1,纵轴为虚部1i,第一个参数为模长(张量),第二个参数为δ(张量),转极坐标后为cosδ+sinδi
    return freqs_cis

def apply_rotary_emb(xq,freqs_cis):#将词向量叠加位置向量,点乘,向量两两转到复平面
    assert xq.shape[-1] % 2 == 0, "The last dimension of xq must be even."
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1],-1,2))#查询向量分成两组
    freqs_cis = reshape_for_broadcast(freqs_cis,xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)#在复数域计算旋转，方便词向量与词向量做余弦，位置与位置做余弦,位置向量和embedding点乘按多项式计算法则,z1*z2=(ac-bd)+(ad+bc)j,(cosδcosβ-sinδsinβ)满足和角公式,结果为模长相乘,角度相加
    return xq_out.type_as(xq)

def reshape_for_broadcast(freqs_cis,x):#形状匹配#写了个bug,但是广播导致训练不受影响
    freqs_cises = freqs_cis[:x.shape[1]]
    return freqs_cises[None, :, None]

class TransformerDecoder(nn.Module):
    def __init__(self,
                 num_layers,  # 解码器的层数
                 input_dim,
                 hide_dim,
                 n_q_heads,
                 n_kv_heads,
                 max_len,
                 cache_max_batch_size=None,
                 cache_max_seq_len=None
                 ):
        super().__init__()

        self._layers = nn.ModuleList(
            [TransformerLayer(input_dim,
                              hide_dim,
                              n_q_heads,
                              n_kv_heads,
                              cache_max_batch_size,
                              cache_max_seq_len) for _ in range(num_layers)]
        )

        self._out_norm = RMSNorm(input_dim)

        _freq_cis = precompute_freqs_cis(input_dim // n_q_heads, max_len)

        self.register_buffer("freq_cis", _freq_cis, persistent=False)

    def forward(self, x, start_pos):
        _x = x
        for _layer in self._layers:
            _x = _layer(_x, self.freq_cis, start_pos)
        return self._out_norm(_x)


class TransformerLayer(nn.Module):
    def __init__(self,
                 input_dim,
                 hide_dim,
                 n_q_heads,
                 n_kv_heads,
                 cache_max_batch_size,
                 cache_max_seq_len):
        super().__init__()

        self._att_norm = RMSNorm(input_dim)

        self._att_layer = MultiHeadAttention(input_dim,
                                    hide_dim,
                                    n_q_heads,
                                    n_kv_heads,
                                    cache_max_batch_size,
                                    cache_max_seq_len)

        self._ffn_norm = RMSNorm(input_dim)

        self._ffn_layer = FFN(input_dim,
                              hide_dim)

    def forward(self, x, freq_cis, start_pos):
        _x = x
        _x = self._att_norm(_x)
        _x = self._att_layer(_x, freq_cis, start_pos)

        _x = x + _x

        _y = _x
        _y = self._ffn_norm(_y)
        _y = self._ffn_layer(_y)

        _y = _y + _x

        return _y


class MultiHeadAttention(nn.Module):

    def __init__(self,
                 input_dim,
                 hide_dim,
                 n_q_heads,
                 n_kv_heads,
                 cache_max_batch_size,
                 cache_max_seq_len
                 ):
        super().__init__()

        self._n_q_heads = n_q_heads
        self._n_kv_heads = n_kv_heads

        self._group = n_q_heads // n_kv_heads

        self._head_size = input_dim // self._n_q_heads

        self._qw = nn.Linear(input_dim, self._head_size * self._n_q_heads)
        self._kw = nn.Linear(input_dim, self._head_size * self._n_kv_heads)
        self._vw = nn.Linear(input_dim, self._head_size * self._n_kv_heads)
        self._ow = nn.Linear(self._head_size * self._n_q_heads, input_dim)

        self._cache_max_batch_size = cache_max_batch_size
        if self._cache_max_batch_size is not None:
            _cache_k = torch.zeros((cache_max_batch_size,
                                    cache_max_seq_len,
                                    n_kv_heads,
                                    self._head_size,
                                    ))
            self.register_buffer("_cache_k", _cache_k, persistent=False)

            _cache_v = torch.zeros((cache_max_batch_size,
                                    cache_max_seq_len,
                                    n_kv_heads,
                                    self._head_size,
                                    ))
            self.register_buffer("_cache_v", _cache_v, persistent=False)

    def forward(self, x, freq_cis, start_pos):
        _bn, _seq, _ = x.shape
        _dk = self._head_size ** 0.5

        _q, _k, _v = self._qw(x), self._kw(x), self._vw(x)

        _q = _q.reshape(_bn, _seq, self._n_q_heads, self._head_size)
        _k = _k.reshape(_bn, _seq, self._n_kv_heads, self._head_size)
        _v = _v.reshape(_bn, _seq, self._n_kv_heads, self._head_size)

        _q = apply_rotary_emb(_q, freq_cis[start_pos:start_pos + _seq])
        _k = apply_rotary_emb(_k, freq_cis[start_pos:start_pos + _seq])

        if self._cache_max_batch_size is not None:
            self._cache_k[:_bn, start_pos: start_pos + _seq] = _k
            self._cache_v[:_bn, start_pos: start_pos + _seq] = _v

            _k = self._cache_k[:_bn, : start_pos + _seq]
            _v = self._cache_v[:_bn, : start_pos + _seq]

        _q = _q.permute(0, 2, 1, 3)
        _k = _k.permute(0, 2, 1, 3)
        _v = _v.permute(0, 2, 1, 3)

        # 处理 GQA: 将 kv heads 复制到 q heads
        _k = _k[:, :, None].repeat(1, 1, self._group, 1, 1).reshape(
            _bn, self._n_q_heads, -1, self._head_size)
        _v = _v[:, :, None].repeat(1, 1, self._group, 1, 1).reshape(
            _bn, self._n_q_heads, -1, self._head_size)

        # _causul = torch.ones(_seq, _seq)
        # _causul = torch.triu(_causul, diagonal=1)
        # _causul[_causul == 1] = -torch.inf
        # _causul = _causul.to(x.device)

        # _score = _q@_k.permute(0, 1, 3, 2)/_dk
        # print(_score.shape)
        # _score = torch.softmax(_score+_causul, dim=-1)

        # _o = _score@_v
        # print(_q.shape, _k.shape, _v.shape)

        if start_pos == 0:
            _o = F.scaled_dot_product_attention(
                _q, _k, _v, attn_mask=None, is_causal=True)
        else:
            _o = F.scaled_dot_product_attention(
                _q, _k, _v, attn_mask=None, is_causal=False)

        _o = _o.permute(0, 2, 1, 3)
        _o = _o.reshape(_bn, _seq, -1)

        return self._ow(_o)

class FFN(nn.Module):
    def __init__(self,input_dim,hidden_dim):
        super().__init__()
        self._w0=nn.Linear(input_dim,hidden_dim)
        self._w1=nn.Linear(input_dim,hidden_dim)
        self._w2=nn.Linear(hidden_dim,input_dim)
        self._gate=nn.SiLU()

    def forward(self,input):
        return self._w2(self._w0(input) * self._gate(self._w1(input)))

class RMSNorm(nn.Module):
    def __init__(self,input_dim,eps=1e-6):
        super().__init__()
        self._w=nn.Parameter(torch.randn(input_dim))
        self.eps=eps

    def forward(self,input):
        # return self._w * input/(torch.norm(input, p=2)+self.eps)#输入为0向量时,L2范数为0,在显卡上触发除0bug
        return self._w * input * torch.rsqrt(input.pow(2).mean(dim=-1, keepdim=True) + self.eps)

class LoraLinear(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            rank: int = 8,
            alpha: float = 1.0,
            dropout: float = 0.0,  # 可选：增加 dropout 支持
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # 1. 主权重（冻结）
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self._freeze_module(self.linear)

        # 2. LoRA 旁路
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        # 3. Pythonic 初始化：通过 apply 递归应用
        self.apply(self._init_weights)

    def _freeze_module(self, module: nn.Module) -> None:
        """工具方法：冻结模块参数"""
        for param in module.parameters():
            param.requires_grad = False

    def _init_weights(self, module: nn.Module) -> None:
        """
        初始化回调，被 apply() 自动调用到每个子模块。
        使用 `is` 判断确保只初始化目标矩阵，不影响其他可能嵌套的 Linear。
        """
        if module is self.lora_A:
            # GPT/LLaMA 风格：正态分布，std=0.02 或 1/sqrt(rank)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif module is self.lora_B:
            # 关键：零初始化，确保训练开始时 delta_W = 0
            nn.init.zeros_(module.weight)
        # elif module is self.linear:
        #     预训练权重由外部加载，此处跳过

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # 主干 frozen，但保留在计算图中（为了合并/解合并的灵活性）
        output = self.linear(input)

        # LoRA 分支
        if self.training and isinstance(self.lora_dropout, nn.Dropout):
            input = self.lora_dropout(input)

        lora_output = self.lora_B(self.lora_A(input)) * self.scaling
        return output + lora_output

    def merge_weights(self) -> "LoraLinear":
        """合并 LoRA 到主权重，推理时可移除旁路计算"""
        self.linear.weight.data += (
                                           self.lora_B.weight.data @ self.lora_A.weight.data
                                   ) * self.scaling
        return self

    def unmerge_weights(self) -> "LoraLinear":
        """解合并，恢复训练状态"""
        self.linear.weight.data -= (
                                           self.lora_B.weight.data @ self.lora_A.weight.data
                                   ) * self.scaling
        return self

    def get_merged_weights(self) -> torch.Tensor:
        """获取合并后的权重（不修改原模块）"""
        return self.linear.weight + (
                self.lora_B.weight @ self.lora_A.weight
        ) * self.scaling

class SkyerConfig(PretrainedConfig):
    model_type = "skyer"  # 自定义模型类型

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.num_layers = kwargs.get("num_layers")
        self.input_dim = kwargs.get("input_dim")
        self.hide_dim = kwargs.get("hide_dim")
        self.n_q_heads = kwargs.get("n_q_heads")
        self.n_kv_heads = kwargs.get("n_kv_heads")
        self.max_pos_len = kwargs.get("max_pos_len")
        self.vocab_size = kwargs.get("vocab_size")
        self.cache_max_batch_size = kwargs.get("cache_max_batch_size")
        self.cache_max_seq_len = kwargs.get("cache_max_seq_len")

        self.pad_token_id = 0
        self.bos_token_id = 2
        self.eos_token_id = 3

        self.auto_map = {
            "AutoModelForCausalLM": "model.SkyerModel",
            "AutoConfig": "model.SkyerConfig"
        }


class SkyerModel(PreTrainedModel):

    def __init__(self, config):
        super().__init__(config)

        self._cache_max_batch_size = config.cache_max_batch_size

        self._emb = nn.Embedding(config.vocab_size, config.input_dim)

        self._tf_layer = TransformerDecoder(
            num_layers=config.num_layers,
            input_dim=config.input_dim,
            hide_dim=config.hide_dim,
            n_q_heads=config.n_q_heads,
            n_kv_heads=config.n_kv_heads,
            max_len=config.max_pos_len,
            cache_max_batch_size=config.cache_max_batch_size,
            cache_max_seq_len=config.cache_max_seq_len,
        )

    def _forward(self, input_ids, start_pos):
        _tokens = self._emb(input_ids)
        _features = self._tf_layer(_tokens, start_pos)
        _outputs = _features @ self._emb.weight.T
        return _outputs

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        _logits = self._forward(input_ids, 0)

        _labels = labels
        _loss = None
        if _labels is not None:
            _labels[_labels < 0] = self.config.pad_token_id
            _o = _logits[:, :-1].reshape(-1, self.config.vocab_size)
            _t = _labels[:, 1:].reshape(-1)

            _loss = F.cross_entropy(_o, _t, ignore_index=self.config.pad_token_id)

        return CausalLMOutputWithPast(
            loss=_loss,
            logits=_logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )

    def _generate(self, ids, start_pos, generation_config):
        _outputs = self._forward(ids, start_pos)
        _output = _outputs[:, -1]
        _weight, _indices = torch.topk(
            _output, generation_config.top_k, dim=-1)
        _probs = self._tsoftmax(_weight, generation_config.temperature)
        _selected_indices = torch.multinomial(_probs, 1)
        _id = torch.gather(_indices, dim=-1, index=_selected_indices)
        return _id

    _generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_k=5
    )

    def generate(self, input_ids, generation_config=_generation_config):
        _ids = input_ids
        _id = self._generate(input_ids, 0, generation_config)

        for _start_pos in range(_ids.shape[1], self.config.cache_max_seq_len):
            _id = self._generate(_id, _start_pos, generation_config)
            if _id == self.config.eos_token_id:
                break
            # yield _id
            _ids = torch.cat((_ids, _id), dim=-1)
        return _ids

    def get_input_embeddings(self):
        return self._emb

    def set_input_embeddings(self, value):
        self._emb = value

    @staticmethod
    def _tsoftmax(xs, temp):
        _o = xs - xs.mean()
        return torch.exp(_o / temp) / (torch.exp(_o / temp).sum(-1) + 1e-5)


AutoConfig.register("skyer", SkyerConfig)
modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["skyer"] = "SkyerModel"

if __name__ == '__main__':
    config = SkyerConfig(num_layers=20,
                         input_dim=2048,
                         hide_dim=1536,
                         n_q_heads=24,
                         n_kv_heads=12,
                         max_pos_len=4096,
                         vocab_size=30000,
                         cache_max_batch_size=1,
                         cache_max_seq_len=128,
                         )

    # 创建模型
    model = SkyerModel(config)
    # model.load_state_dict(torch.load(
    #     f"/root/workspace/myllm/mp_rank_00_model_states.pt", weights_only=False)["module"])

    # 保存模型
    save_directory = "./weights"
    model.save_pretrained(save_directory)
    import shutil
    shutil.copy2("model.py", save_directory)

    print("Model and configuration saved successfully.")