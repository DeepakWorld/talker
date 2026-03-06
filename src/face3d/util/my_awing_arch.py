import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def calculate_points(heatmaps):
    B, N, H, W = heatmaps.shape
    HW = H * W
    BN_range = np.arange(B * N)
    heatline = heatmaps.reshape(B, N, HW)
    indexes = np.argmax(heatline, axis=2)
    preds = np.stack((indexes % W, indexes // W), axis=2)
    # NumPy 2.x fix
    preds = preds.astype(float, copy=False)
    inr = indexes.ravel()
    heatline = heatline.reshape(B * N, HW)
    
    inr_p1 = np.clip(inr + 1, 0, HW - 1)
    inr_m1 = np.clip(inr - 1, 0, HW - 1)
    x_up, x_down = heatline[BN_range, inr_p1], heatline[BN_range, inr_m1]
    
    inr_pW = np.clip(inr + W, 0, HW - 1)
    inr_mW = np.clip(inr - W, 0, HW - 1)
    y_up, y_down = heatline[BN_range, inr_pW], heatline[BN_range, inr_mW]

    think_diff = np.sign(np.stack((x_up - x_down, y_up - y_down), axis=1)) * .25
    preds += think_diff.reshape(B, N, 2)
    preds += .5
    return preds

class AddCoordsTh(nn.Module):
    def __init__(self, x_dim=64, y_dim=64, with_r=False, with_boundary=False):
        super(AddCoordsTh, self).__init__()
        self.x_dim, self.y_dim, self.with_r, self.with_boundary = x_dim, y_dim, with_r, with_boundary

    def forward(self, input_tensor, heatmap=None):
        B, C, H, W = input_tensor.shape
        device = input_tensor.device
        xx_range = torch.arange(W, device=device).view(1, 1, 1, W).expand(B, 1, H, W).float() / (W - 1) * 2 - 1
        yy_range = torch.arange(H, device=device).view(1, 1, H, 1).expand(B, 1, H, W).float() / (H - 1) * 2 - 1
        ret = torch.cat([input_tensor, xx_range, yy_range], dim=1)
        if self.with_r:
            rr = torch.sqrt(torch.pow(xx_range, 2) + torch.pow(yy_range, 2))
            ret = torch.cat([ret, rr / (rr.max() + 1e-6)], dim=1)
        if self.with_boundary and heatmap is not None:
            boundary = torch.clamp(heatmap[:, -1:, :, :], 0.0, 1.0)
            ret = torch.cat([ret, torch.where(boundary > 0.05, xx_range, torch.zeros_like(xx_range)), 
                             torch.where(boundary > 0.05, yy_range, torch.zeros_like(yy_range))], dim=1)
        return ret

class CoordConvTh(nn.Module):
    def __init__(self, x_dim, y_dim, with_r, with_boundary, in_channels, first_one=False, **kwargs):
        super(CoordConvTh, self).__init__()
        self.addcoords = AddCoordsTh(x_dim, y_dim, with_r, with_boundary)
        in_channels += 2
        if with_r: in_channels += 1
        if with_boundary and not first_one: in_channels += 2
        self.conv = nn.Conv2d(in_channels, **kwargs)
    def forward(self, x, heatmap=None):
        x = self.addcoords(x, heatmap)
        return self.conv(x), x[:, 1:3, :, :]

def conv3x3(in_planes, out_planes, strd=1, padding=1, bias=False):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=strd, padding=padding, bias=bias)

class ConvBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super(ConvBlock, self).__init__()
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm2d(in_planes), nn.BatchNorm2d(int(out_planes/2)), nn.BatchNorm2d(int(out_planes/4))
        self.conv1, self.conv2, self.conv3 = conv3x3(in_planes, int(out_planes/2)), conv3x3(int(out_planes/2), int(out_planes/4)), conv3x3(int(out_planes/4), int(out_planes/4))
        self.downsample = nn.Sequential(nn.BatchNorm2d(in_planes), nn.ReLU(True), nn.Conv2d(in_planes, out_planes, 1, bias=False)) if in_planes != out_planes else None
    def forward(self, x):
        residual = x
        out1 = self.conv1(F.relu(self.bn1(x), True))
        out2 = self.conv2(F.relu(self.bn2(out1), True))
        out3 = self.conv3(F.relu(self.bn3(out2), True))
        out = torch.cat((out1, out2, out3), 1)
        if self.downsample: residual = self.downsample(residual)
        return out + residual

class HourGlass(nn.Module):
    def __init__(self, num_modules, depth, num_features, first_one=False):
        super(HourGlass, self).__init__()
        self.depth = depth
        self.coordconv = CoordConvTh(64, 64, True, True, 256, first_one, out_channels=256, kernel_size=1, padding=0)
        self._generate_network(self.depth)
    def _generate_network(self, level):
        self.add_module(f'b1_{level}', ConvBlock(256, 256))
        self.add_module(f'b2_{level}', ConvBlock(256, 256))
        if level > 1: self._generate_network(level - 1)
        else: self.add_module(f'b2_plus_{level}', ConvBlock(256, 256))
        self.add_module(f'b3_{level}', ConvBlock(256, 256))
    def _forward(self, level, inp):
        up1 = self._modules[f'b1_{level}'](inp)
        low1 = self._modules[f'b2_{level}'](F.avg_pool2d(inp, 2, stride=2))
        low2 = self._forward(level - 1, low1) if level > 1 else self._modules[f'b2_plus_{level}'](low1)
        low3 = self._modules[f'b3_{level}'](low2)
        return up1 + F.interpolate(low3, scale_factor=2, mode='nearest')
    def forward(self, x, heatmap):
        x, last_channel = self.coordconv(x, heatmap)
        return self._forward(self.depth, x), last_channel

class FAN(nn.Module):
    def __init__(self, num_modules=1, end_relu=False, gray_scale=False, num_landmarks=68, device='cuda'):
        super(FAN, self).__init__()
        self.device, self.num_modules, self.end_relu = device, num_modules, end_relu
        self.conv1 = CoordConvTh(256, 256, True, False, 3, out_channels=64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2, self.conv3, self.conv4 = ConvBlock(64, 128), ConvBlock(128, 128), ConvBlock(128, 256)
        for i in range(self.num_modules):
            self.add_module(f'm{i}', HourGlass(1, 4, 256, (i==0)))
            self.add_module(f'top_m_{i}', ConvBlock(256, 256))
            self.add_module(f'conv_last{i}', nn.Conv2d(256, 256, 1))
            self.add_module(f'bn_end{i}', nn.BatchNorm2d(256))
            self.add_module(f'l{i}', nn.Conv2d(256, num_landmarks + 1, 1))
            if i < self.num_modules - 1:
                self.add_module(f'bl{i}', nn.Conv2d(256, 256, 1))
                self.add_module(f'al{i}', nn.Conv2d(num_landmarks + 1, 256, 1))
    def forward(self, x):
        x, _ = self.conv1(x)
        x = F.relu(self.bn1(x), True)
        x = F.avg_pool2d(self.conv2(x), 2, stride=2)
        x = self.conv3(x)
        x = self.conv4(x)
        previous, outputs, boundary_channels, tmp_out = x, [], [], None
        for i in range(self.num_modules):
            hg, boundary_channel = self._modules[f'm{i}'](previous, tmp_out)
            ll = F.relu(self._modules[f'bn_end{i}'](self._modules[f'conv_last{i}'](self._modules[f'top_m_{i}'](hg))), True)
            tmp_out = self._modules[f'l{i}'](ll)
            if self.end_relu: tmp_out = F.relu(tmp_out)
            outputs.append(tmp_out); boundary_channels.append(boundary_channel)
            if i < self.num_modules - 1:
                previous = previous + self._modules[f'bl{i}'](ll) + self._modules[f'al{i}'](tmp_out)
        return outputs, boundary_channels
    def get_landmarks(self, img):
        H, W, _ = img.shape
        img_res = cv2.resize(img, (256, 256))
        inp = torch.from_numpy(np.ascontiguousarray(img_res[..., ::-1].transpose((2, 0, 1)))).float().to(self.device).div(255.0).unsqueeze(0)
        outputs, _ = self.forward(inp)
        heatmaps = outputs[-1][:, :-1, :, :].detach().cpu().numpy()
        return calculate_points(heatmaps).reshape(-1, 2) * (W/64, H/64)