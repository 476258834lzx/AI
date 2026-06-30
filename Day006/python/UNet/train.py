import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import torch.nn
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from data import Mydataset
from net import *
from torch import optim
from torchvision.utils import save_image
from shared.losses import SegmentationLosses
from shared.training_utils import get_device, load_weights

os.environ['KMP_DUPLICATE_LIB_OK']='True'
DEVICE=get_device()

class Train:
    def __init__(self,img_dir,weights_dir,result_path):
        #初始化
        self.summaryWriter=SummaryWriter("logs")
        self.result_path=result_path

        #加载训练数据
        self.dataset=Mydataset(img_dir)
        self.dataloader=DataLoader(self.dataset,1,True,drop_last=True,num_workers=1)

        #加载模型
        self.net=net().to(DEVICE)

        # 加载预训练权重
        self.weights_dir=weights_dir
        load_weights(self.net, os.path.join(self.weights_dir,"last.pt"))

        #优化算法
        self.opt=optim.Adam(self.net.parameters())
        # self.opt=optim.SGD(self.net.parameters(),lr=0.01,momentum=0.9)
        # self.exp_lr_scheduler=optim.lr_scheduler.StepLR(self.opt,step_size=150,gamma=0.5)

        #损失函数
        self.loss_function=SegmentationLosses(criterion_weight=torch.tensor([0.035225969, 0.072890643, 0.389344428])).to(DEVICE)

    def __call__(self):
        epoch=0
        while True:
            for i,(xs,ys) in enumerate(self.dataloader):
                xs,ys=xs.to(DEVICE),ys.long().to(DEVICE)
                xs_=self.net(xs)

                loss=self.loss_function(xs_,ys)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                print(loss)
                if epoch%2==0:
                    self.summaryWriter.add_scalars("loss", {"train_loss": loss}, i)

                #没有使用PIL p模式打开，纯黑掩码看不着
                # x=xs[0]
                # x_=xs_[0]
                # y=ys[0]
                #
                # img=torch.stack([x,x_,y],dim=0)
                # save_image(img.cpu(),os.path.join(self.result_path,f"{i}.png"))

            epoch+=1
            if epoch%10==0:
                torch.save(self.net.state_dict(), f"{self.weights_dir}/{epoch}.pt")

if __name__ == '__main__':
    train = Train("data","weights","result")
    train()