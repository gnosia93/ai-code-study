# PyTorch 12주 실전 마스터 북: 기초부터 영상 분석·생성 및 SAM 3 지식 증류까지

> **대상 환경:** 로컬 데스크톱 (NVIDIA 16GB GPU × 2장, 총 32GB VRAM) + AWS 클라우드 보조 활용  
> **최종 목표:** PyTorch 핵심 원리 체화 → 비디오 데이터 분석(추적/분할) → 확산 모델 기반 영상 생성(LoRA 파인튜닝) → 듀얼 GPU 기반 **SAM 3 → TinyViT 지식 증류 및 영상 인페인팅** 파이프라인 구축

---

## 목차
1. [전체 12주 로드맵 요약](#1-전체-12주-로드맵-요약)
2. [1단계 (1~2주 차): PyTorch 핵심 뼈대 & 멀티 GPU(DDP) 환경 세팅](#2-1단계-12주-차-pytorch-핵심-뼈대--멀티-gpuddp-환경-세팅)
3. [2단계 (3~5주 차): 컴퓨터 비전 & 영상 분석(Video Understanding)](#3-2단계-35주-차-컴퓨터-비전--영상-분석video-understanding)
4. [3단계 (6~9주 차): 영상 생성(Video Generation) 원리 & LoRA 파인튜닝](#4-3단계-69주-차-영상-생성video-generation-원리--lora-파인튜닝)
5. [4단계 (10~12주 차): 캡스톤 — SAM 3 지식 증류 & 분석-생성 융합](#5-4단계-1012주-차-캡스톤--sam-3-지식-증류--분석-생성-융합)
6. [환경 구축 및 AWS 활용 가이드](#6-환경-구축-및-aws-활용-가이드)

---

## 1. 전체 12주 로드맵 요약

| 단계 | 기간 | 핵심 주제 | 주요 기술 및 모델 | 주차별 산출물 |
| :--- | :---: | :--- | :--- | :--- |
| **1단계** | **1~2주** | PyTorch 기초 & 멀티 GPU | Tensor, `DataLoader`, 5단계 학습 루프, `AMP`, `DDP` | CIFAR-10 분류기 & 듀얼 GPU 분산 학습 스크립트 |
| **2단계** | **3~5주** | 영상 분석 (인식/분할) | OpenCV, `decord`, `timm`(TinyViT), U-Net, Dice Loss | 커스텀 비디오 프레임 로더 & 객체 분할(Segmentation) 모델 |
| **3단계** | **6~9주** | 영상 생성 (확산 모델) | VAE, DiT/UNet, Hugging Face `diffusers`, LoRA | 나만의 스타일/움직임을 학습시킨 LoRA 비디오 생성기 |
| **4단계** | **10~12주** | 실전 캡스톤 (경량화/융합) | `facebook/sam3`, 지식 증류(KD), Video Inpainting | **SAM 3 → TinyViT 증류 모델** & 영상 내 객체 교체 파이프라인 |

---

## 2. 1단계 (1~2주 차): PyTorch 핵심 뼈대 & 멀티 GPU(DDP) 환경 세팅

### [1주 차] PyTorch 기초 문법과 5단계 학습 루프 체화
* **학습 목표:** 텐서 차원 조작, 재현성 시드 고정, 데이터 파이프라인, 순전파/역전파 루프를 외부 참고 없이 스스로 작성합니다.
* **핵심 개념:**
  * `torch.manual_seed(42)` 및 CUDA 결정론적 설정으로 실험 재현성(Reproducibility) 확보
  * `Dataset`과 `DataLoader(shuffle=True, pin_memory=True)` 동작 원리
  * `nn.Conv2d`, `nn.BatchNorm2d`, `nn.Flatten()`을 활용한 특징 맵(`feat`) 및 원시 점수(`logits`) 반환 구조
  * **학습 5단계 공식:** `zero_grad()` → `forward()` → `loss()` → `backward()` → `step()`
  * `torch.amp.autocast` 및 `GradScaler`를 이용한 혼합 정밀도(FP16) 학습

#### 1주 차 실습 코드 (`week1_practice.py`)
```python
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 1. 데이터 파이프라인
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
val_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

# 2. 모델 정의 (logits와 feat 동시 반환)
class SimpleVisionNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        logits = self.classifier(feat)
        return logits, feat

model = SimpleVisionNet(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

# 3. 학습 및 검증 루프
for epoch in range(1, 6):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits, _ = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    print(f"Epoch [{epoch:02d}/05] | Train Loss: {total_loss/total:.4f} | Acc: {correct/total*100:.2f}%")
```

---

### [2주 차] 로컬 듀얼 GPU(16GB × 2) 분산 학습(DDP) 마스터
* **학습 목표:** 보유한 GPU 2장(`cuda:0`, `cuda:1`)을 동시에 가동하여 학습 속도를 높이는 분산 데이터 병렬 처리(`DistributedDataParallel`)를 익힙니다.
* **핵심 개념:**
  * `DataParallel(DP)` 대신 `DistributedDataParallel(DDP)`을 써야 하는 이유 (GIL 병목 해소 및 GPU 간 메모리 균형)
  * `DistributedSampler`를 통한 데이터 분할 및 에포크별 `sampler.set_epoch(epoch)` 호출
  * `torchrun --nproc_per_node=2` 실행 명령어 이해

#### 2주 차 핵심 코드 (`week2_ddp.py`)
```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms

# 실행 명령어: torchrun --nproc_per_node=2 week2_ddp.py
def main():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.CIFAR10(root="./data", train=True, download=(local_rank == 0), transform=transform)
    dist.barrier() # 0번 GPU가 다운로드를 마칠 때까지 대기

    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(dataset, batch_size=128, sampler=sampler, num_workers=4, pin_memory=True)

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
    ddp_model = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 4):
        sampler.set_epoch(epoch) # 매 에포크마다 GPU별 데이터 셔플 순서 변경
        ddp_model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(ddp_model(x), y)
            loss.backward()
            optimizer.step()
        if local_rank == 0:
            print(f"[DDP 2-GPU] Epoch {epoch}/3 완료")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

---

## 3. 2단계 (3~5주 차): 컴퓨터 비전 & 영상 분석(Video Understanding)

### [3주 차] 전이 학습(Transfer Learning) & `timm` 백본 활용
* **학습 목표:** 사전 학습된 최신 백본(`TinyViT`, `MobileNetV3`, `ResNet`)을 불러와 내 데이터에 맞게 미세 조정(Fine-tuning)합니다.
* **핵심 개념:**
  * `timm.create_model(..., pretrained=True, features_only=True)` 활용법
  * 백본 동결(`param.requires_grad = False`) 후 헤드만 학습하는 1단계 전략과 전체 미세 조정 2단계 전략

#### 3주 차 핵심 코드 (`week3_timm_transfer.py`)
```python
import timm
import torch
import torch.nn as nn

# 사전 학습된 TinyViT 백본 로드
model = timm.create_model("tiny_vit_5m_224.dist_in22k_ft_in1k", pretrained=True, num_classes=5)

# 백본 파라미터 동결 후 마지막 분류 헤드만 학습 설정
for name, param in model.named_parameters():
    if "head" not in name:
        param.requires_grad = False

# 학습 가능한 파라미터만 옵티마이저에 전달
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
print("학습 대상 파라미터 수:", sum(p.numel() for p in model.parameters() if p.requires_grad))
```

---

### [4주 차] 고화질 동영상 데이터 고속 로딩 파이프라인
* **학습 목표:** 수십 개의 `.mp4` 영상 파일을 메모리 폭발 없이 빠르게 디코딩하여 `(Batch, Time, Channels, Height, Width)` 텐서로 변환합니다.
* **핵심 개념:**
  * OpenCV(`cv2.VideoCapture`) 대비 C++ 기반 고속 디코더 `decord` (`VideoReader`) 활용
  * 프레임 스트라이드(`frame_stride`) 및 균등 샘플링(Uniform Sampling)으로 클립 추출

#### 4주 차 핵심 코드 (`week4_video_loader.py`)
```python
import torch
from torch.utils.data import Dataset, DataLoader
from decord import VideoReader, cpu
import numpy as np

class FastVideoClipDataset(Dataset):
    def __init__(self, video_paths, labels, num_frames=16, img_size=224):
        self.video_paths = video_paths
        self.labels = labels
        self.num_frames = num_frames
        self.img_size = img_size

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        vr = VideoReader(self.video_paths[idx], ctx=cpu(0), width=self.img_size, height=self.img_size)
        total_frames = len(vr)
        # 전체 영상에서 균등 간격으로 num_frames개 인덱스 추출
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        frames = vr.get_batch(indices).asnumpy()  # (T, H, W, C)
        
        # (T, H, W, C) -> (C, T, H, W) 정규화 텐서 변환
        tensor_clip = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
        return tensor_clip, self.labels[idx]
```

---

### [5주 차] 픽셀 단위 객체 분할(Segmentation) & 손실 함수
* **학습 목표:** 단순 분류를 넘어 영상 프레임 속 특정 물체의 윤곽선을 픽셀 단위로 예측하는 세그멘테이션 모델을 구축합니다.
* **핵심 개념:**
  * 인코더-디코더(U-Net / ConvTranspose2d) 구조와 해상도 복원
  * `BCEWithLogitsLoss`와 `Dice Loss`를 결합한 경계선 정교화 손실 함수

#### 5주 차 핵심 코드 (`week5_segmentation.py`)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def bce_dice_loss(pred_logits, target_mask):
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_mask)
    probs = torch.sigmoid(pred_logits)
    inter = (probs * target_mask).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + target_mask.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter / union).mean()
    return bce + dice
```

---

## 4. 3단계 (6~9주 차): 영상 생성(Video Generation) 원리 & LoRA 파인튜닝

### [6주 차] 오토인코더(VAE)와 잠재 공간(Latent Space) 이해
* **학습 목표:** 고해상도 영상을 그대로 생성할 때 발생하는 VRAM 부족을 해결하는 3D VAE 압축/복원 원리를 익힙니다.
* **핵심 개념:**
  * 픽셀 공간(`256×256×3`) → 잠재 공간(`32×32×4`) 압축 비율과 연산 효율
  * 재매개변수화 트릭(Reparameterization Trick)과 복원 손실(MSE + Perceptual Loss)

---

### [7주 차] 확산 모델(Diffusion)의 노이즈 예측과 스케줄러 원리
* **학습 목표:** 순수 가우시안 노이즈에서 점진적으로 노이즈를 제거(Denoising)하여 선명한 프레임 시퀀스를 생성하는 수학적·코드적 원리를 이해합니다.
* **핵심 개념:**
  * Forward Process(노이즈 추가)와 Reverse Process(노이즈 예측 및 제거)
  * DDPM, DDIM, Flow Matching 스케줄러의 차이점

#### 7주 차 핵심 코드 (`week7_diffusion_step.py`)
```python
import torch
import torch.nn.functional as F

# 확산 모델 학습의 핵심: 임의의 시점 t에서 노이즈를 섞고 모델이 그 노이즈를 맞추도록 학습
def diffusion_train_step(model, clean_latents, noise_scheduler):
    noise = torch.randn_like(clean_latents)
    bsz = clean_latents.shape[0]
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=clean_latents.device).long()
    
    # 원본 잠재 벡터에 t 시점만큼 노이즈 추가
    noisy_latents = noise_scheduler.add_noise(clean_latents, noise, timesteps)
    
    # 모델이 추가된 노이즈를 예측
    noise_pred = model(noisy_latents, timesteps).sample
    loss = F.mse_loss(noise_pred, noise)
    return loss
```

---

### [8주 차] Hugging Face `diffusers`로 오픈소스 비디오 생성 모델 추론
* **학습 목표:** 16GB VRAM 환경에서 메모리 최적화 기법(`enable_model_cpu_offload`, `vae.enable_tiling`)을 적용해 최신 오픈소스 비디오 생성 모델을 구동합니다.
* **핵심 개념:**
  * Text-to-Video(T2V) 및 Image-to-Video(I2V) 파이프라인 구조
  * 16GB VRAM 한계를 극복하기 위한 `bfloat16` 정밀도, VAE Slicing/Tiling 옵션

#### 8주 차 핵심 코드 (`week8_video_gen_infer.py`)
```python
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

# 16GB VRAM에 최적화된 비디오 생성 파이프라인 로드
pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16)
pipe.enable_model_cpu_offload()  # 사용하지 않는 모듈을 CPU로 오프로드해 VRAM 절약
pipe.vae.enable_tiling()         # 고해상도 디코딩 시 타일 단위로 분할 처리

prompt = "A golden retriever running through a sunlit forest, cinematic 4k, slow motion"
video_frames = pipe(prompt=prompt, num_videos_per_prompt=1, num_inference_steps=30, num_frames=49).frames[0]
export_to_video(video_frames, "generated_dog.mp4", fps=8)
```

---

### [9주 차] 비디오 생성 모델 LoRA(Low-Rank Adaptation) 파인튜닝
* **학습 목표:** 전체 모델(수 GB)을 다 학습하지 않고, `peft` 라이브러리를 사용해 저랭크 어댑터(LoRA)만 학습시켜 나만의 영상 스타일이나 특정 피사체 움직임을 주입합니다.
* **핵심 개념:**
  * `LoraConfig(r=16, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"])`
  * 학습된 LoRA 가중치(`.safetensors`) 저장 및 추론 시 가중치 병합(`load_lora_weights`)

---

## 5. 4단계 (10~12주 차): 캡스톤 — SAM 3 지식 증류 & 분석-생성 융합

### [10주 차] 공식 `facebook/sam3` 비디오 추적 및 마스크 추출 파이프라인
* **학습 목표:** Hugging Face `Sam3VideoModel`을 사용해 텍스트 프롬프트만으로 영상 전체 프레임에서 원하는 객체의 정교한 마스크와 특징을 추출합니다.
* **사전 준비:** Hugging Face에서 `facebook/sam3` 모델 접근 승인 후 `huggingface-cli login` 완료

#### 10주 차 핵심 코드 (`week10_sam3_teacher.py`)
```python
import cv2
import torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

device = torch.device("cuda:0")
model_id = "facebook/sam3"

processor = Sam3VideoProcessor.from_pretrained(model_id)
teacher_model = Sam3VideoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
teacher_model.eval()

# 영상 프레임 로드
cap = cv2.VideoCapture("sample_video.mp4")
frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for ret, f in iter(lambda: cap.read(), (False, None))]
cap.release()

# SAM 3 비디오 세션 실행 및 텍스트 프롬프트 입력
session = processor.init_video_session(video=frames, inference_device=device, dtype=torch.bfloat16)
session = processor.add_text_prompt(inference_session=session, text="person")

teacher_masks = {}
with torch.no_grad():
    for out in teacher_model.propagate_in_video_iterator(inference_session=session):
        processed = processor.postprocess_outputs(session, out)
        if processed["masks"] is not None and len(processed["masks"]) > 0:
            teacher_masks[out.frame_idx] = processed["masks"].detach().float().cpu()

print(f"SAM 3 마스크 추출 완료 프레임 수: {len(teacher_masks)}")
```

---

### [11주 차] 듀얼 GPU(16GB × 2) 기반 SAM 3 → TinyViT 지식 증류
* **학습 목표:** 무거운 SAM 3(Teacher)의 지식을 경량 `TinyViT`(Student)에 이식하여 실시간 추론이 가능한 초경량 모델을 완성합니다.
* **핵심 아키텍처:**
  * `cuda:0`에서 SAM 3가 추출한 마스크/특징을 타겟으로 설정
  * `cuda:1`에서 `TinyViTStudentSegmenter`가 `BCE + Dice + Feature MSE` 손실 함수로 증류 학습 수행

#### 11주 차 핵심 코드 (`week11_sam3_distillation.py`)
```python
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class TinyViTStudentSegmenter(nn.Module):
    def __init__(self, backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, features_only=True)
        last_ch = self.backbone.feature_info.channels()[-1] # 320

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(last_ch, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1)
        )

    def forward(self, x):
        feats = self.backbone(x)
        last_feat = feats[-1]
        mask_logits = self.decoder(last_feat)
        return mask_logits, last_feat

def distillation_loss(s_logits, t_mask):
    bce = F.binary_cross_entropy_with_logits(s_logits, t_mask)
    probs = torch.sigmoid(s_logits)
    inter = (probs * t_mask).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + t_mask.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter / union).mean()
    return bce + dice

# Student 모델을 cuda:1에 배치하여 학습
student_device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
student = TinyViTStudentSegmenter().to(student_device)
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
```

---

### [12주 차] 최종 캡스톤 — 영상 분석(마스킹) + 영상 생성(인페인팅) 융합
* **학습 목표:** 11주 차에 경량화한 `TinyViT` 모델로 영상 속 특정 객체를 실시간으로 분리(분석)한 뒤, 3단계에서 배운 확산 모델(Inpainting Pipeline)에 해당 마스크와 프롬프트를 넘겨 **영상 속 객체나 배경을 자연스럽게 교체하는 엔드투엔드(End-to-End) 파이프라인**을 완성합니다.
* **파이프라인 흐름:**
  1. **입력:** 원본 동영상(`input.mp4`) + 교체 명령 프롬프트
  2. **분석(경량 TinyViT):** 초당 수십 프레임 속도로 타겟 객체의 이진 마스크 시퀀스 생성
  3. **생성(Diffusion Inpainting):** 원본 프레임 + 생성된 마스크 + 텍스트 프롬프트를 입력해 마스크 영역만 새로운 객체/배경으로 합성
  4. **성능 벤치마크:** 원본 SAM 3 사용 시 vs 증류된 TinyViT 사용 시의 **전체 처리 시간(FPS), VRAM 점유율, 마스크 정확도(mIoU)** 비교 리포트 작성

---

## 6. 환경 구축 및 AWS 활용 가이드

### 1. 로컬 데스크톱 초기 설치 명령어
```bash
# 1. 가상환경 생성 및 활성화
conda create -n video_ai python=3.12 -y
conda activate video_ai

# 2. PyTorch (CUDA 12.x 기준) 및 필수 비전/생성 패키지 설치
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install --upgrade transformers diffusers accelerate peft timm decord opencv-python pillow

# 3. Hugging Face 로그인 (SAM 3 및 생성 모델 다운로드용)
huggingface-cli login
```

### 2. 로컬 16GB × 2 vs AWS 클라우드 역할 분담 전략
* **로컬 데스크톱 (주력 연구실):**
  * 1~12주 차의 모든 코드 작성, 디버깅, 소규모 데이터셋 학습, 추론 테스트는 **추가 비용이 없는 로컬 GPU 2장**에서 수행합니다.
  * 16GB VRAM 2장은 `cuda:0`(Teacher/분석)와 `cuda:1`(Student/생성)으로 역할을 분리할 때 가장 효율이 높습니다.
* **AWS 클라우드 (확장 컴퓨팅):**
  * 로컬에서 코드와 파이프라인 검증을 100% 끝낸 뒤, **수천 개 이상의 고해상도 비디오 데이터셋으로 대규모 LoRA 파인튜닝이나 전체 증류 학습을 장시간 돌려야 할 때만** AWS EC2(`g5.12xlarge` - A10G 24GB × 4장, 또는 `p4d` 시리즈) 스팟(Spot) 인스턴스를 짧은 시간 동안 가동하여 학습 후 가중치만 다운로드합니다.
