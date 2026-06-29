import torch


def bert_collate_fn(data, tokenizer, max_length=500):
    """Collate function for BERT-based text classification.

    Shared by emotion_cls and weibo_cls training pipelines.

    Args:
        data: list of (text, label) tuples from the dataset
        tokenizer: a BertTokenizer instance
        max_length: maximum sequence length for tokenization

    Returns:
        (input_ids, attention_mask, token_type_ids, labels) tensors
    """
    sentes = [i[0] for i in data]
    labels = [i[1] for i in data]
    data = tokenizer.batch_encode_plus(
        batch_text_or_text_pairs=sentes,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
        return_length=True,
    )
    input_ids = data['input_ids']
    attention_mask = data['attention_mask']
    token_type_ids = data['token_type_ids']
    labels = torch.LongTensor(labels)
    return input_ids, attention_mask, token_type_ids, labels
