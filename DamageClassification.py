import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import mobilenet_v2
from torchvision.transforms import v2














LabelsDic = {
    'dirty': 0,
    'damaged': 1,
    'vandalized': 2,
    'faded': 3,
    'obscured': 4,
    'undamaged': 5
}
ReverseLD = {v: k for k, v in LabelsDic.items()}

class EDGE(nn.Module):
    #Image should have shape (Batch, InChannel, Y, X)
    #Weights should have shape (OutChannel, Inchannel/Groups(default 1), Y, X)
    K_Blur = torch.tensor([[[
        [ 1, 4, 6, 4, 1],
        [ 4,16,24,16, 4],
        [ 6,24,36,24, 6],
        [ 4,16,24,16, 4],
        [ 1, 4, 6, 4, 1],
    ]]], dtype=torch.float32) / 256
    K_Edge = torch.tensor([[[
        [-1,-1,-1],
        [-1, 8,-1],
        [-1,-1,-1],
    ]]], dtype=torch.float32) * -1
    #K_Edge = K_Edge.repeat(3, 1, 1).repeat(3, 1, 1, 1)
    
    def __init__(self, keepInput: bool = True, mergeEdges: bool = True):
        super().__init__()
        self.keepInput = keepInput
        self.mergeEdges = mergeEdges
        
    def forward(self, inChannels):
        """
        Tensor Batch, Color/Channel, Y, X
        """
        c, h, w = inChannels.shape
        
        edgeChannels = torch.zeros(c, h, w, dtype=torch.float32)
        for i in range(c):
            cc = inChannels[i, :, :].unsqueeze(0)
            #cc = F.conv2d(cc, self.K_Blur, padding='same')
            cc = F.conv2d(cc, self.K_Edge, padding='same')
            cc = cc.clamp(0, 1)
            edgeChannels[i] = cc
        
        if self.mergeEdges:
            edgeChannels = edgeChannels.max(dim = 0).values.unsqueeze(0)
        
        if self.keepInput:
            outChannels = torch.zeros(c + edgeChannels.shape[0], h, w, dtype=torch.float32)
            for i in range(c):
                outChannels[i] = inChannels[i]
            for j in range(edgeChannels.shape[0]):
                outChannels[i + 1 + j] = edgeChannels[j]
        else:
            outChannels = edgeChannels
        return outChannels


PreProcess = v2.Compose([                   #Preprocessing steps to get dataset to appropriate format
    v2.Resize(None, max_size=224),          #Resizes to 224px long side
    v2.Pad(100),
    v2.CenterCrop(224),                     #Crops excess on long sidev2.ToImage(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    EDGE(),
    v2.Normalize(mean=[0.485, 0.456, 0.406, .5], std=[0.229, 0.224, 0.225, .25]),    #Normalizes image because apparently the (pretrained)model likes that
])

def MakeModel():
    model = mobilenet_v2(weights=None)

    old_conv = model.features[0][0]
    #Create a new convolution with 4 input channels
    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False)

    #Copy pretrained RGB weights
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = old_conv.weight
        # Initialize the 4th channel as the average of RGB filters
        new_conv.weight[:, 3:4, :, :] = old_conv.weight.mean(dim=1, keepdim=True)

    #Replace the original convolution
    model.features[0][0] = new_conv
    model.load_state_dict(torch.load(f"./DCModel", weights_only=True,  map_location=torch.device('cpu')))
    return model