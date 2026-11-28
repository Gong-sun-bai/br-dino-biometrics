
def finetune_dino(config: argparse.Namespace, encoder: nn.Module):
    dino_lora = DINOEncoderLoRA(
        encoder=encoder,
        r=config.r,
        n_classes=config.n_classes,
        emb_dim=config.emb_dim,
        img_dim=config.img_dim,
        use_lora=config.use_lora,
        use_fpn=config.use_fpn,
    ).cuda()

    if config.lora_weights:
        dino_lora.load_parameters(config.lora_weights)

    # . 数据准备
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("正在加载 CASIA-WebFace 数据集...")
    full_dataset = CasiaWebFaceDataset(
        root_dir=DATA_ROOT,
        num_identities=500,      # 训练 500 类人脸
        images_per_identity=20,
        transform=transform
    )

    # 划分训练/验证
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, num_workers=4)

    # Finetuning for segmentation
    criterion = nn.CrossEntropyLoss(ignore_index=255).cuda()
    optimizer = bnb.optim.AdamW8bit(dino_lora.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # Scheduler start warm-up with steady incline, at config.warmup_epochs, start cosine annealing    
    warmup_sched  = LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / config.warmup_epochs))
    cos_sched = CosineAnnealingLR(optimizer, T_max=config.epochs - config.warmup_epochs, eta_min=config.min_lr)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cos_sched], milestones=[config.warmup_epochs])
    
    # Log training and validation metrics
    metrics = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
    }

    for epoch in range(config.epochs):
        dino_lora.train()

        for images, masks in train_loader:
            images = images.float().cuda()
            masks = masks.long().cuda()
            optimizer.zero_grad()

            logits = dino_lora(images)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()
    
        scheduler.step()

        if epoch % 5 == 0:
            y_hat = torch.sigmoid(logits)
            validate_epoch(dino_lora, val_loader, criterion, metrics)
            dino_lora.save_parameters(f"output/{config.exp_name}_e{epoch}.pt")

            if config.debug:
                # Visualize some of the batch and write to files when debugging
                visualize_overlay(
                    images, y_hat, config.n_classes, filename=f"viz_{epoch}"
                )

            logging.info(
                f"Epoch: {epoch} - val IoU: {metrics['val_iou'][-1]} "
                f"- val loss {metrics['val_loss'][-1]}"
            )

    # Log metrics & save model the final values
    # Saves only loRA parameters and classifer
    dino_lora.save_parameters(f"output/{config.exp_name}.pt")
    with open(f"output/{config.exp_name}_metrics.json", "w") as f:
        json.dump(metrics, f)
################################################################################

def finetune_dino(config: argparse.Namespace, encoder: nn.Module):

    # 1. 数据准备 (针对 CASIA-WebFace)
    transform = transforms.Compose([
        transforms.Resize(config.img_dim), # 使用 config 中的维度
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    logging.info("正在加载 CASIA-WebFace 数据集...")
    full_dataset = CasiaWebFaceDataset(
        root_dir=config.data_root, # 建议从 config 传入
        num_identities=500,
        images_per_identity=20,
        transform=transform
    )

    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, num_workers=4)


    # 2. 模型初始化 (LoRA + Classifier)
    # 注意：分类任务通常不需要 use_fpn，除非您在做稠密预测
    dino_lora = DINOEncoderLoRA(
        encoder=encoder,
        r=config.r,
        emb_dim=config.emb_dim,
        img_dim=config.img_dim,
        n_classes=full_dataset.n_classes,
        use_lora=config.use_lora,
        use_fpn=config.use_fpn,
    ).cuda()

    if config.lora_weights:
        dino_lora.load_parameters(config.lora_weights)

    # 3. 优化器与损失函数
    criterion = nn.CrossEntropyLoss().cuda()
    optimizer = bnb.optim.AdamW8bit(dino_lora.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    # 显存优化：混合精度
    scaler = torch.amp.GradScaler('cuda')
    grad_accum = getattr(config, 'grad_accum', 32) # 如果 config 没定义则默认为 32

    # 学习率调度
    warmup_sched = LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / config.warmup_epochs))
    cos_sched = CosineAnnealingLR(optimizer, T_max=config.epochs - config.warmup_epochs, eta_min=config.min_lr)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cos_sched], milestones=[config.warmup_epochs])
    
    metrics = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [], # 从 iou 改为 acc
    }

    # 4. 训练循环
    for epoch in range(config.epochs):
        dino_lora.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        optimizer.zero_grad()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")

        for i, (images, labels) in enumerate(loop):
            images = images.cuda()
            labels = labels.cuda()

            # 使用混合精度
            with torch.amp.autocast('cuda'):
                logits = dino_lora(images)
                loss = criterion(logits, labels)
                loss = loss / grad_accum # 梯度累加分摊损失
            
            scaler.scale(loss).backward()
            
            if (i + 1) % grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            # 统计指标
            running_loss += loss.item() * grad_accum
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            
            loop.set_postfix(loss=f"{running_loss/(i+1):.4f}", acc=f"{correct/total:.4f}")
    
        scheduler.step()
        metrics["train_loss"].append(running_loss / len(train_loader))

        # 5. 验证逻辑
        if epoch % 1 == 0: # 建议每轮都验证，或按 config 调整
            dino_lora.eval()
            val_loss = 0.0
            val_correct = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.cuda()
                    labels = labels.cuda()
                    
                    with torch.amp.autocast('cuda'):
                        logits = dino_lora(images)
                        loss = criterion(logits, labels)
                    
                    val_loss += loss.item()
                    val_correct += (logits.argmax(1) == labels).sum().item()
            
            curr_val_acc = val_correct / val_size
            metrics["val_loss"].append(val_loss / len(val_loader))
            metrics["val_acc"].append(curr_val_acc)

            # 保存模型权重
            dino_lora.save_parameters(f"output/{config.exp_name}_e{epoch}.pt")

            logging.info(
                f"Epoch: {epoch+1} - val Acc: {curr_val_acc:.4f} "
                f"- val Loss: {metrics['val_loss'][-1]:.4f}"
            )

    # 6. 保存最终结果
    dino_lora.save_parameters(f"output/{config.exp_name}_final.pt")
    with open(f"output/{config.exp_name}_metrics.json", "w") as f:
        json.dump(metrics, f)



######################################################################################
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DINOEncoderLoRA(nn.Module):
    def __init__(
        self,
        encoder,
        r: int = 3,
        emb_dim: int = 1024,
        n_classes: int = 1000,
        use_lora: bool = False,
        use_fpn: bool = False,
        img_dim: tuple[int, int] = (520, 520),
    ):
        """The DINOv2 encoder-decoder model for finetuning to downstream tasks.

        Args:
            encoder (nn.Module): The ViT encoder model loaded with the DINOv2 model weights.
            r (int, optional): The rank parameter of the LoRA weights. Defaults to 3.
            emb_dim (int, optional): The embedding dimension of the encoder. Defaults to 1024.
            n_classes (int, optional): The number of classes to output. Defaults to 1000.
            use_lora (bool, optional): Determines whether to use LoRA. Defaults to False.
            use_fpn (bool, optional): Determines whether to use the FPN decoder. Defaults to
                False.
            img_dim (tuple[int, int], optional): The input image dimension. Defaults to
                (520, 520).
        """
        super().__init__()
        assert img_dim[0] % encoder.patch_size == 0, "Wrong input shape for patches"
        assert r > 0

        self.emb_dim = emb_dim
        self.img_dim = img_dim
        self.use_lora = use_lora

        # Number of previous layers to use as input
        self.inter_layers = 4
        self.use_fpn = use_fpn

        self.encoder = encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Decoder
        # Patch size is given by (490/14)**2 = 35 * 35
        if self.use_fpn:
            self.decoder = FPNDecoder(
                emb_dim,
                inter_layers=self.inter_layers,
                out_channels=128,
                patch_h=int(img_dim[0] / encoder.patch_size),
                patch_w=int(img_dim[1] / encoder.patch_size),
                n_classes=n_classes,
            )
        else:
            self.decoder = LinearClassifier(
                emb_dim,
                patch_h=int(img_dim[0] / encoder.patch_size),
                patch_w=int(img_dim[1] / encoder.patch_size),
                n_classes=n_classes,
            )

        # Add LoRA layers to the encoder
        if self.use_lora:
            self.lora_layers = list(range(len(self.encoder.blocks)))
            self.w_a = []
            self.w_b = []

            for i, block in enumerate(self.encoder.blocks):
                if i not in self.lora_layers:
                    continue
                w_qkv_linear = block.attn.qkv
                dim = w_qkv_linear.in_features

                w_a_linear_q, w_b_linear_q = self._create_lora_layer(dim, r)
                w_a_linear_v, w_b_linear_v = self._create_lora_layer(dim, r)

                self.w_a.extend([w_a_linear_q, w_a_linear_v])
                self.w_b.extend([w_b_linear_q, w_b_linear_v])

                block.attn.qkv = LoRA(
                    w_qkv_linear,
                    w_a_linear_q,
                    w_b_linear_q,
                    w_a_linear_v,
                    w_b_linear_v,
                )
            self._reset_lora_parameters()

    def _create_lora_layer(self, dim: int, r: int):
        w_a = nn.Linear(dim, r, bias=False)
        w_b = nn.Linear(r, dim, bias=False)
        return w_a, w_b

    def _reset_lora_parameters(self) -> None:
        for w_a in self.w_a:
            nn.init.kaiming_uniform_(w_a.weight, a=math.sqrt(5))
        for w_b in self.w_b:
            nn.init.zeros_(w_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # If the FPN decoder is used, we take the n last layers for
        # our decoder to get a better segmentation result.
        if self.use_fpn:
            # Potentially even better to take a different depths
            feature = self.encoder.get_intermediate_layers(
                x, n=self.inter_layers, reshape=True
            )
            logits = self.decoder(feature)

        else:
            feature = self.encoder.forward_features(x)

            # get the patch embeddings - so we exclude the CLS token
            patch_embeddings = feature["x_norm_patchtokens"]
            logits = self.decoder(patch_embeddings)

        logits = F.interpolate(
            logits,
            size=x.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        return logits

    def save_parameters(self, filename: str) -> None:
        """Save the LoRA weights and decoder weights to a .pt file

        Args:
            filename (str): Filename of the weights
        """
        w_a, w_b = {}, {}
        if self.use_lora:
            w_a = {f"w_a_{i:03d}": self.w_a[i].weight for i in range(len(self.w_a))}
            w_b = {f"w_b_{i:03d}": self.w_b[i].weight for i in range(len(self.w_a))}

        decoder_weights = self.decoder.state_dict()
        torch.save({**w_a, **w_b, **decoder_weights}, filename)

    def load_parameters(self, filename: str) -> None:
        """Load the LoRA and decoder weights from a file

        Args:
            filename (str): File name of the weights
        """
        state_dict = torch.load(filename)

        # Load the LoRA parameters
        if self.use_lora:
            for i, w_A_linear in enumerate(self.w_a):
                saved_key = f"w_a_{i:03d}"
                saved_tensor = state_dict[saved_key]
                w_A_linear.weight = nn.Parameter(saved_tensor)

            for i, w_B_linear in enumerate(self.w_b):
                saved_key = f"w_b_{i:03d}"
                saved_tensor = state_dict[saved_key]
                w_B_linear.weight = nn.Parameter(saved_tensor)

        # Load decoder parameters
        decoder_head_dict = self.decoder.state_dict()
        decoder_head_keys = [k for k in decoder_head_dict.keys()]
        decoder_state_dict = {k: state_dict[k] for k in decoder_head_keys}

        self.decoder.load_state_dict(decoder_state_dict)