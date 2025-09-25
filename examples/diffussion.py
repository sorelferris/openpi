import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa
import torchvision
import torchvision.transforms as transforms

# -----------------------
# 超参数
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
timesteps = 200
batch_size = 128
epochs = 20
lr = 1e-3
num_classes = 10

# beta / alpha 线性调度
beta = torch.linspace(1e-4, 0.02, timesteps).to(device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)

# -----------------------
# 数据集
# -----------------------
transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x - 0.5) * 2),  # [-1,1]
    ]
)
trainset = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)


# -----------------------
# 前向扩散 q_sample
# -----------------------
def q_sample(x0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_ab = torch.sqrt(alpha_bar[t])[:, None, None, None]
    sqrt_one_minus_ab = torch.sqrt(1 - alpha_bar[t])[:, None, None, None]
    return sqrt_ab * x0 + sqrt_one_minus_ab * noise


# -----------------------
# 残差块
# -----------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.relu(self.block(x) + self.skip(x))


# -----------------------
# 条件 U-Net
# -----------------------
class ConditionalUNet(nn.Module):
    def __init__(self, num_classes, max_timesteps=1000, time_embed_dim=32):
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, 32)
        self.time_embed = nn.Embedding(max_timesteps, time_embed_dim)
        self.res1 = ResBlock(1 + 32 + time_embed_dim, 64)
        self.res2 = ResBlock(64, 64)
        self.out = nn.Conv2d(64, 1, 3, padding=1)

    def forward(self, x, t, y):
        y_emb = self.label_embed(y)[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        t_emb = self.time_embed(t)[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        x_in = torch.cat([x, y_emb, t_emb], dim=1)
        h = self.res1(x_in)
        h = self.res2(h)
        return self.out(h)


model = ConditionalUNet(num_classes, max_timesteps=timesteps).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# -----------------------
# 训练循环
# -----------------------
for epoch in range(epochs):
    for x0, y in trainloader:
        x0, y = x0.to(device), y.to(device)
        t = torch.randint(0, timesteps, (x0.size(0),), device=device).long()
        noise = torch.randn_like(x0)
        xt = q_sample(x0, t, noise)
        noise_pred = model(xt, t, y)
        loss = F.mse_loss(noise_pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss.item():.4f}")


# -----------------------
# 条件采样函数
# -----------------------
@torch.no_grad()
def p_sample(model, xt, t, y):
    # Ensure we have scalar timestep values for the alpha/beta arrays
    t_scalar = int(t.item()) if isinstance(t, torch.Tensor) and t.numel() == 1 else int(t)
    beta_t = beta[t_scalar]
    alpha_t = alpha[t_scalar]
    alpha_bar_t = alpha_bar[t_scalar]

    # For the model embedding, we need a timestep tensor with shape (batch,)
    if isinstance(t, torch.Tensor) and t.dim() == 1 and t.size(0) == xt.size(0):
        t_model = t.to(device).long()
    else:
        t_model = torch.full((xt.size(0),), t_scalar, device=device, dtype=torch.long)

    noise_pred = model(xt, t_model, y)
    coef1 = 1 / torch.sqrt(alpha_t)
    coef2 = beta_t / torch.sqrt(1 - alpha_bar_t)
    noise = torch.randn_like(xt) if t_scalar > 0 else torch.zeros_like(xt)
    return coef1 * (xt - coef2 * noise_pred) + torch.sqrt(beta_t) * noise


@torch.no_grad()
def sample(model, y_label, n=16):
    y = torch.tensor([y_label] * n, device=device)
    xt = torch.randn(n, 1, 28, 28, device=device)
    for t in reversed(range(timesteps)):
        xt = p_sample(model, xt, t, y)
    return xt


# -----------------------
# 生成数字 '3'
# -----------------------
samples = sample(model, y_label=3, n=16)
grid = torchvision.utils.make_grid(samples, nrow=4, normalize=True)
plt.imshow(grid.permute(1, 2, 0).cpu())
plt.axis("off")
plt.savefig("generated_3s.png")
