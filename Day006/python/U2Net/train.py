import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import torch.optim as optim
from torch.utils.data import DataLoader
from data import Mydataset
from net import *
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
from torch import multiprocessing as mp
from torch.amp import autocast as autocast, GradScaler as GradScaler
from shared.losses import SegmentationLosses
from shared.training_utils import load_weights

class Train:
    def __init__(self, rank, world_size,img_dir,weights_dir):
        self.summaryWriter = SummaryWriter("logs")
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")
        self.batch_size = 2
        self.lr = 0.002
        self.num_epochs = 10000000
        self.scaler = GradScaler()

        # 初始化分布式训练
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:12345",
            rank=rank,
            world_size=world_size
        )

        # 加载数据
        train_dataset = Mydataset(img_dir)
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0, pin_memory=True, sampler=train_sampler)

        # 初始化模型和优化器
        self.model = U2NET().to(self.device)

        self.weights_dir = weights_dir
        if dist.get_rank() == 0:
            load_weights(self.model, os.path.join(self.weights_dir, "last.pt"))

        self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        self.model = DDP(self.model, device_ids=[self.rank],find_unused_parameters=True, bucket_cap_mb=25)
        self.criterion = SegmentationLosses(criterion_weight=torch.Tensor([0.035225969, 0.072890643, 0.389344428])).to(self.device)
        self.optimizer = optim.NAdam(self.model.parameters(), lr=self.lr)

    def train(self):
        for epoch in range(self.num_epochs):
            self.train_loader.sampler.set_epoch(epoch)
            sum_loss=0
            account=len(self.train_loader)
            for i, (data, target) in enumerate(self.train_loader):
                self.model.train()
                data, target = data.to(self.device), target.long().to(self.device)

                self.optimizer.zero_grad()
                with autocast():
                    d0,d1,d2,d3,d4,d5,d6 = self.model(data)
                    loss0 = self.criterion(d0, target)
                    loss1 = self.criterion(d1, target)
                    loss2 = self.criterion(d2, target)
                    loss3 = self.criterion(d3, target)
                    loss4 = self.criterion(d4, target)
                    loss5 = self.criterion(d5, target)
                    loss6 = self.criterion(d6, target)
                    loss = loss0 + loss1 + loss2 + loss3 + loss4 + loss5 + loss6
                self.scaler(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                sum_loss+=loss.item()
                if i % 10 == 0:
                    print("Rank %d, Epoch %d, Batch %d, Loss %.4f" % (self.rank, epoch, i, loss.item()))
            if epoch%1==0 and dist.get_rank() == 0:
                torch.save(self.model.module.state_dict(), f"{self.weights_dir}/{epoch}.pt")
                self.summaryWriter.add_scalars("loss", {"train_loss": sum_loss/account}, epoch)
        torch.cuda.empty_cache()

def run(rank, world_size):
    train = Train(rank,world_size,"data","weights")
    train.train()

if __name__ == "__main__":
    num_gpus = 4
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "12345"
    mp.spawn(run, args=(num_gpus,), nprocs=num_gpus, join=True)
