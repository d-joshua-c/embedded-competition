# Embedded Competition

## introduction

This is a simple introduction to the embedded competition project. the target of competition is to design and implement an embedded system that can perform a specific task or set of tasks.

## topic

A Better Embodied Intelligence Data Collector.

## computer vision

The STM32N647 is purpose-built for edge AI vision. This section documents the hardware and software conditions for computer vision development on this board.

### Hardware capabilities for vision

| Component | Specification | Role |
|-----------|--------------|------|
| **NPU (Neural-ART 14)** | 4 convolutional accelerators (288 INT8 MAC/cycle), 10 stream engines, on-the-fly weight decompression, hardware trigger from DCMIPP | Hardware inference acceleration |
| **IMX335 camera** | MIPI-CSI 2-lane, 5MP, with ISP (auto-exposure + auto-white-balance) | Primary vision input |
| **OV5640 camera** | DVP 8-bit parallel, 5MP, SCCB control, auto-focus | Secondary vision input |
| **DCMIPP** | Camera pixel pipeline: parallel (8-16 bit) + CSI-2 input, 3 pipe outputs (dump/main/ancillary), Raw Bayer 8-14 bit, YUV422/420, RGB888/565 | Camera → memory routing |
| **ISP** | Demosaicing, black level, bad pixel, color correction (CCM), AE/AWB algorithms | Image signal processing |
| **LTDC display** | 1080p60, 24-bit RGB, 2-layer composition, CLUT, gamma, DMA2D | Result visualization |
| **NeoChrom GPU2D** | VLIW fragment processor, TSC4/6 texture decompression, 8x MSAA | GUI rendering acceleration |
| **H.264 encoder** | 1080p30 hardware encoding + JPEG 300 Mpixel/s | Video recording |
| **SRAM (4.2 MB)** | 128 KB DTCM + 64 KB ITCM + ~3.5 MB AXISRAM + 128 KB VENCRAM + 256 KB NPU cache | Frame buffers + model weights + inference workspace |

#### DCMIPP dual-pipe architecture

All 5 AI examples use DCMIPP with dual-pipe routing — this is the key architectural pattern:

```
IMX335 (MIPI-CSI 2-lane)
    │
    ▼
  DCMIPP (Camera Pixel Pipeline)
    │
    ├── PIPE1 ──→ ISP ──→ LTDC Layer 0 (BG)  → LCD display (800×480, camera feed)
    │
    └── PIPE2 ──→ ISP ──→ NN input buffer     → NPU inference (model input size)
```

- **PIPE1** runs continuously for real-time camera preview
- **PIPE2** runs in continuous or snapshot mode depending on application
- Center-crop is applied via `CMW_Aspect_ratio_manual_roi` to match model aspect ratio
- All frame buffers are placed in **HyperRAM** (`.EXTRAM` section)

#### NPU memory layout

| Memory | Size | Speed | Purpose |
|--------|------|-------|---------|
| AXISRAM3-6 (NPU NIC) | 1.792 MB | 1 GHz | High-bandwidth activation buffers (NPU dedicated) |
| NPU cache (CACHEAXI) | 256 KB | — | NPU read/write cache (reclaimable as system RAM) |
| HyperRAM (XSPI1) | 16 MB | ~800 MB/s | Frame buffers, intermediate results, read/write workspace |
| NOR Flash (XSPI2) | 256 Mbit (~32 MB) | ~800 MB/s | Model weights (read-only), NPU binary blobs |

> [!TIP]
> NPU has a **hardware trigger from DCMIPP** — the camera pipeline can signal the NPU directly without CPU intervention, enabling zero-copy camera→NPU inference paths.

#### Display: 2-layer LTDC

| Layer | Format | Purpose |
|-------|--------|---------|
| Layer 0 (BG) | RGB565 or RGB888 | Camera video feed (double/triple buffered) |
| Layer 1 (FG) | ARGB4444 | Text overlay: FPS, inference time, detection results (double buffered) |

### Software stack

```
┌─────────────────────────────────────────────────────────────────────┐
│  APPLICATION                                                        │
│  Example projects (991-995): detection, classification, segmentation│
│  pose estimation, hand landmarks                                    │
├─────────────────────────────────────────────────────────────────────┤
│  VISION MODEL POST-PROCESSING  (STM32_VISION_MODELS_PP)             │
│  YOLOv5/v8, SSD, MoveNet, DeepLabV3 — NMS, IoU, softmax, sigmoid  │
│  MVE (Helium) SIMD optimized                                       │
├─────────────────────────────────────────────────────────────────────┤
│  ST.AI RUNTIME  (stai.h)                                            │
│  Network create → init → run lifecycle, buffer/tensor management    │
├─────────────────────────────────────────────────────────────────────┤
│  NPU RUNTIME  (ll_aton.h + ll_aton_runtime.h)                       │
│  Epoch-block execution: 4× CONVACC + 10× STRENG + Pool/Arith/Activ │
│  Stream switch routing, weight decompression, cipher engines        │
├─────────────────────────────────────────────────────────────────────┤
│  IMAGE PROCESSING LIBRARY  (STM32_IMAGE_PROCESSING_LIBRARY)         │
│  Bilinear & nearest-neighbor resize for uint8 RGB images            │
├─────────────────────────────────────────────────────────────────────┤
│  ISP MIDDLEWARE  (STM32_MW_ISP)                                     │
│  Demosaicing, black level, bad pixel, color correction              │
│  AE (evision), AWB (evision), statistics gathering                  │
├─────────────────────────────────────────────────────────────────────┤
│  CAMERA MIDDLEWARE  (STM32_MW_CAMERA)                               │
│  Sensor-agnostic API: Init/Start/Stop, brightness/contrast/gain    │
│  Supports: IMX335, VD66GY, VD55G1                                  │
├─────────────────────────────────────────────────────────────────────┤
│  BSP CAMERA DRIVERS  (OV5640, IMX335)                               │
│  OV5640: DVP, SCCB, auto-focus, RGB565/JPEG                        │
│  IMX335: MIPI-CSI, I2C, ISP background process                     │
├─────────────────────────────────────────────────────────────────────┤
│  HAL / DCMIPP / XSPI / LTDC  (STM32CubeN6 Package)                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 5 AI application examples

All located at `04_Source_Code/SoftwarePackage/Projects/99_Applications/`.

#### Comparison

| Feature | 991 People Detection | 992 Classification | 993 Segmentation | 994 Pose Estimation | 995 Hand Landmarks |
|---------|:---:|:---:|:---:|:---:|:---:|
| **Model** | Tiny YOLOv2 | EfficientNet-V2B1 | YOLOv8n-seg | YOLOv8n-pose | PalmDet + HandLM |
| **Input size** | 224×224 | 240×240 | 256×256 | 256×256 | 192×192 + 224×224 |
| **Quantization** | INT8→FP32 | INT8→FP32 | INT8→INT8+FP32 | INT8→FP32 | INT8→FP32 |
| **Classes** | 2 (person) | 101 (Food-101) | 80 (COCO) | 1 (person) | N/A |
| **Output** | Bounding boxes | Class label | Masks + BBoxes | 17-keypoint skeleton | 21 hand landmarks |
| **RTOS** | ThreadX | Bare-metal | Bare-metal | ThreadX | ThreadX |
| **Threads** | 4 | 1 | 1 | 4 | 3 |
| **NN mode** | Continuous | Snapshot | Snapshot | Continuous | Continuous |
| **Models** | 1 | 1 | 1 | 1 | **2** (cascade) |
| **Flash usage** | ~10.5 MB | ~8.7 MB | ~3.4 MB | ~3.2 MB | ~4.4 MB |

#### 991 — People Detection

- **Model**: `tiny_yolo_v2_224_int8.tflite` — Tiny YOLOv2, 224×224, INT8
- **Pipeline**: 4-thread (NN → PP → DP → ISP), double-buffered continuous capture
- **Postprocess**: YOLOv2 NMS (conf 0.6, IoU 0.3, max 10 boxes)
- **Output**: Bounding boxes with "person" label overlaid on camera feed

#### 992 — Image Classification

- **Model**: `efficientnet_v2B1_240_fft_qdq_int8.onnx` — EfficientNet-V2B1, 240×240, INT8
- **Pipeline**: Single-threaded bare-metal loop, snapshot mode
- **Postprocess**: Argmax on 101-class output (Food-101 dataset)
- **Output**: Top-1 class name + confidence percentage

#### 993 — Instance Segmentation

- **Model**: `yolov8n_256_quant_pc_uf_seg_coco-st.tflite` — YOLOv8n-seg, 256×256, INT8
- **Pipeline**: Single-threaded bare-metal loop, snapshot mode
- **Postprocess**: YOLOv8 segmentation with NMS → 64×64 per-instance masks (32 channels)
- **Output**: Color-coded semi-transparent mask overlay + bounding boxes for 80 COCO classes

#### 994 — Multi-Pose Estimation

- **Model**: `yolov8n_256_quant_pc_uf_pose_coco-st.tflite` — YOLOv8n-pose, 256×256, INT8
- **Pipeline**: 4-thread, triple-buffered continuous capture (unique among all apps)
- **Postprocess**: YOLOv8 pose with NMS (conf 0.75, IoU 0.5) → 17 COCO keypoints per person
- **Output**: Skeleton overlay — 17 keypoints as circles + 19 bone connections as color-coded lines

#### 995 — Hand Landmarks (most complex)

- **Models**: Two-stage cascade:
  1. **Palm Detection**: `033_palm_detection_full_quant_pc_uf_od.tflite` (192×192, INT8) — finds hand bounding box
  2. **Hand Landmarks**: `hand_landmarks_full_224_int8_pc.tflite` (224×224, INT8) — estimates 21 3D keypoints
- **Pipeline**: 3-thread, tracking mode — palm detection runs only when no hand is tracked; subsequent frames use predicted ROI
- **Special**: CPU-based ROI cropping + bilinear resize from camera frame (not via DCMIPP)
- **Output**: 21 landmark points + 21 bone connections for hand skeleton

### Model deployment workflow

1. **Train/obtain model** in TFLite or ONNX format (quantized INT8)
2. **Optimize with STEdgeAI Core** (`stedgeai generate`) targeting `stm32n6` — generates NPU graph code + weight blobs (`.ecblobs`)
3. **Flash model weights** to external Octal NOR Flash (typically 1-10 MB per model)
4. **Runtime**: ST.AI Runtime (`stai_runtime_init`) → NPU Runtime (`LL_ATON_RT_Main`) executes epoch-blocks autonomously

> [!NOTE]
> STEdgeAI Core tool is located at `06_Software/Applications/STEdgeAI_Core/`. It converts TFLite/ONNX models into NPU-optimized epoch blocks with INT8 quantization, weight decompression, and memory pool configuration.

#### STEdgeAI command example

```bash
stedgeai generate \
  --model <model.tflite or model.onnx> \
  --target stm32n6 \
  --st-neural-art default@user_neuralart.json \
  --input-data-type uint8 --output-data-type float32 \
  --no-inputs-allocation --no-outputs-allocation
```

Outputs: `network.c` (runtime wrapper), `network_ecblobs.h` (epoch descriptors), `network_data.xSPI2.bin` (NPU binary blob).

#### Compiler optimization flags (from `user_neuralart.json`)

| Flag | Purpose |
|------|---------|
| `--enable-epoch-controller` | NPU autonomous execution (no CPU intervention per epoch) |
| `--native-float` | Allow float ops on NPU (not forced full quantization) |
| `--optimization 3` / `--Os` | Aggressive optimization, code-size bias |
| `--Omax-ca-pipe 4` | Max 4 conv accelerator pipeline stages |
| `--Ocache-opt` | Optimize NPU cache utilization |
| `--enable-virtual-mem-pools` | Merge SRAM strips into virtual pools |

### Supported post-processing models

The vision models PP library (`STM32_VISION_MODELS_PP`) provides ready-to-use post-processing with Helium SIMD optimization:

| Task | Supported models | Key functions |
|------|-----------------|---------------|
| Object detection | YOLOv5, YOLOv8, YOLOv2, SSD, CenterNet, YOLOX-ST | `od_yolov8_pp_process()`, NMS, score filtering |
| Pose estimation | MoveNet, YOLOv8-pose | `spe_movenet_pp_process()`, `mpe_yolov8_pp_process()` |
| Semantic segmentation | DeepLabV3 | `sseg_deeplabv3_pp_process()`, per-pixel class labels |
| Instance segmentation | YOLOv8-seg | `od_yolov8_pp_process()` + mask decode |

### Quick reference: vision-related files

#### AI application examples

| Path | Description | Importance |
|------|-------------|:----------:|
| `Projects/99_Applications/991_AI_People_Detection/` | People detection with Tiny YOLOv2 (4-thread pipeline) | ★★★★★ |
| `Projects/99_Applications/992_AI_Image_Classification/` | Food-101 classification with EfficientNet-V2B1 (simplest) | ★★★★☆ |
| `Projects/99_Applications/993_AI_Instance_Segmentation/` | 80-class instance segmentation with YOLOv8n-seg | ★★★★★ |
| `Projects/99_Applications/994_AI_Multi_Pose_Estimation/` | Multi-person pose with YOLOv8n-pose (triple-buffered) | ★★★★★ |
| `Projects/99_Applications/995_AI_Hand_Landmarks/` | Two-stage cascade: palm detection + 21-landmark hand tracking | ★★★★★ |

#### AI middleware

| Path | Description | Importance |
|------|-------------|:----------:|
| `Middlewares/AI/Inc/stai.h` | ST.AI Runtime public API (v1.0.0) | ★★★★★ |
| `Middlewares/AI/Npu/ll_aton/ll_aton.h` | NPU low-level driver (accelerators + stream engines) | ★★★★★ |
| `Middlewares/AI/Npu/ll_aton/ll_aton_runtime.h` | NPU runtime (epoch block scheduler) | ★★★★★ |
| `Middlewares/AI/Npu/ll_aton/ll_aton_lib.h` | NPU HW library ops (Concat, Softmax, Transpose, DMA) | ★★★★☆ |

#### Camera & ISP

| Path | Description | Importance |
|------|-------------|:----------:|
| `Middlewares/STM32_MW_CAMERA/cmw_camera.h` | Camera middleware API (sensor-agnostic) | ★★★★★ |
| `Middlewares/STM32_MW_ISP/isp/Inc/isp_api.h` | ISP API (AEC, AWB, statistics, demosaic) | ★★★★★ |
| `Middlewares/STM32_MW_ISP/evision/Inc/evision-api-st-ae.h` | Auto-exposure algorithm | ★★★★☆ |
| `Middlewares/STM32_MW_ISP/evision/Inc/evision-api-awb.h` | Auto-white-balance algorithm | ★★★★☆ |
| `Drivers/BSP/OV5640/ov5640.h` | OV5640 DVP camera driver | ★★★★☆ |
| `Drivers/BSP/IMX335/imx335.h` | IMX335 MIPI-CSI camera driver | ★★★★★ |

#### Image processing & post-processing

| Path | Description | Importance |
|------|-------------|:----------:|
| `Middlewares/STM32_IMAGE_PROCESSING_LIBRARY/Inc/IPL_resize.h` | Bilinear/nearest resize for uint8 RGB | ★★★★★ |
| `Middlewares/STM32_VISION_MODELS_PP/Inc/od_yolov8_pp_if.h` | YOLOv8 detection/segmentation post-processing | ★★★★★ |
| `Middlewares/STM32_VISION_MODELS_PP/Inc/od_yolov5_pp_if.h` | YOLOv5 detection post-processing | ★★★★☆ |
| `Middlewares/STM32_VISION_MODELS_PP/Inc/spe_movenet_pp_if.h` | MoveNet pose estimation post-processing | ★★★★☆ |
| `Middlewares/STM32_VISION_MODELS_PP/Inc/sseg_deeplabv3_pp_if.h` | DeepLabV3 semantic segmentation post-processing | ★★★★☆ |
| `Middlewares/STM32_VISION_MODELS_PP/Src/vision_models_pp.h` | PP utility functions (sigmoid, softmax, IoU, argmax) | ★★★★☆ |

#### Tools & documentation

| Path | Description | Importance |
|------|-------------|:----------:|
| `06_Software/Applications/STEdgeAI_Core/` | Model optimization & NPU deployment tool | ★★★★★ |
| `08_STM32_Reference/rm0486-*.pdf` | Reference Manual — NPU, DCMIPP, ISP register descriptions | ★★★★★ |

## Development board

The project uses the **ALIENTEK ATK-DNN647** development board (正点原子), based on the **STM32N647** microcontroller (ARM Cortex-M55 with NPU). The system consists of two boards connected via 160-pin board-to-board connectors:

- **ATK-CNN647B** — Core module (核心板): MCU + memory + LTDC LCD
- **ATK-DNN647** — Base board (底板): all peripheral expansion

### Chip capabilities (STM32N647)

| Feature | Details |
|---------|---------|
| CPU | ARM Cortex-M55 (ARMv8.1-M, 4-stage pipeline, T32 instruction set) |
| NPU | Neural-ART 14 — 4 convolutional accelerators, 10 stream engines, on-the-fly weight decompression |
| GPU | NeoChrom 2.5D GPU — VLIW fragment processor, TSC4/6 texture decompression, 8x MSAA |
| FPU | Half / single / double precision floating point |
| DSP | Helium (M-Profile Vector Extension) for SIMD — integer & FP vector ops |
| Video encoder | H.264 (1080p30) + JPEG (300 Mpixel/s) |
| Display | LTDC 1080p60, 24-bit RGB, 2-layer composition, CLUT, gamma, DMA2D |
| SRAM | **4.2 MB** on-chip (128 KB DTCM + 64 KB ITCM + ~3.5 MB AXISRAM + 128 KB VENCRAM + 256 KB NPU cache) |
| Flash | **No internal flash** — code runs from external XSPI NOR Flash |
| External memory | 3× XSPI (HyperRAM, Octal NOR), FMC (SRAM/PSRAM/SDRAM), 2× SDMMC (eMMC, SD) |
| Ethernet | 10/100M MAC with RMII, IEEE 1588 PTP |
| USB | 2× USB OTG 2.0 HS (480 Mbps), USB Type-C PD3 |
| FDCAN | 3× Flexible Data-rate CAN with TT-CAN |
| Timers | 18+ timers: 2 advanced (6-ch complementary), 4 general-purpose (32/16-bit), 6 basic, 4 LPTIM |
| ADC | 12-bit SAR, dual ADC, up to 16 external channels |
| DMA | HPDMA (16-ch, AXI, linked-list) + GPDMA (7-ch, AHB) |
| Security | TrustZone, RIF multi-tenancy, MCE (on-the-fly XSPI encryption), SAES/AES, PKA (RSA/ECC), HASH (SHA), RNG |
| Power | SMPS core supply (0.8V), voltage scaling, Sleep/Stop/Standby modes |

> [!NOTE]
> The STM32N647 has **no internal flash** — all code boots from external NOR Flash via XSPI. The 4.2 MB on-chip SRAM is unusually large for an MCU, enabling complex AI models and GUI buffers entirely in SRAM.

### ATK-CNN647B — Core module (核心板)

| Peripheral | Interface | Details |
|------------|-----------|---------|
| HyperRAM (W958D8NBYA5I) | XSPI Port 1 | 8-bit, 1.8V, pseudo-static RAM |
| Octal NOR Flash (MX25UM25645G) | XSPI Port 2 | 8-bit, 1.8V, 256Mbit |
| SD NAND (MKDV16GIL) | SDMMC2 | 16GB embedded storage |
| LTDC LCD (24-bit RGB) | Parallel | R0-R7, G0-G7, B0-B7 + HSYNC/VSYNC/DE/CLK |
| Touch panel | I2C2 + SPI | GT9xxx/FT5206 capacitive touch |
| USB OTG 1 | USB 2.0 | Type-C connector |
| UART | USART1 | Debug serial |
| I2C | I2C2, I2C4 | Sensor bus (to base board) |
| SWD debug | PA13/PA14 | 3-pin debug header |
| LED / Button | GPIO | LED0 (PG10), WK_UP (PC13) |

~70 unused GPIOs brought out to board-to-board connectors for expansion.

### ATK-DNN647 — Base board (底板)

| Category | Peripheral | Interface | Details |
|----------|------------|-----------|---------|
| **Network** | Ethernet PHY (YT8512C) | RMII | 10/100M, RJ45 with magnetics |
| **Audio** | Codec (ES8388) | SAI1 (I2S) | Stereo ADC/DAC, LINE_IN, PHONE, MIC |
| **Audio** | Speaker amp (LTK8002D) | Analog | Mono Class-D output |
| **Audio** | SPDIF receiver | S/PDIF | Optical digital audio input (DNN647 only) |
| **Camera** | DVP camera (OV5640) | DCMI | 8-bit parallel, 5MP, shared with USART1 |
| **Camera** | MIPI-CSI camera (IMX335) | CSI 2-lane | 5MP, dedicated CSI connector |
| **Display** | TFT LCD | FMC 8080 | 16-bit parallel interface |
| **Display** | OLED | SPI | 0.96"/1.3" OLED header |
| **Storage** | TF card slot | SDMMC1 | MicroSD, 4-bit mode |
| **Sensor** | 6-axis IMU (QMI8658A) | I2C4 | Accelerometer + Gyroscope |
| **Sensor** | Magnetometer (QMC6308) | I2C4 | 3-axis compass |
| **Sensor** | Ambient light/proximity (AP3216C) | I2C4 | ALS + PS sensor |
| **Sensor** | Temperature (DS18B20) | 1-Wire | Digital thermometer |
| **Sensor** | Temp/humidity (DHT11) | 1-Wire | Temperature + humidity |
| **Sensor** | Touchscreen (GT9xxx/FT5206) | I2C/SPI | Capacitive or resistive |
| **Wireless** | NRF24L01 header | SPI5 | 2.4GHz transceiver module |
| **Serial** | USB-UART (CH340C) | USB Type-C | USB to USART1 bridge |
| **Serial** | RS232 (TPT3232) | UART7 | DB9 female connector |
| **Serial** | RS485 (TPT8485) | USART3 | Terminal block with RE/DE control |
| **Bus** | FDCAN3 | FDCAN | CAN bus terminal block |
| **USB** | USB Host | OTG1 | Type-A, power-switched (SI2301) |
| **USB** | USB Slave | OTG2 | Mini-B connector |
| **Input** | 4 push buttons | GPIO | KEY0 (PC6), KEY1 (PD1), KEY2 (PG11), WK_UP (PC13) |
| **Input** | IR remote receiver | TIM1 (PE9) | Infrared remote control |
| **Input** | Capacitive touch pad | TIM2 (PF6) | Touch button |
| **Output** | 10× WS2812B RGB LEDs | PWM+DMA (PF1) | Addressable LED strip |
| **Output** | Buzzer | GPIO (PD3) | Piezo buzzer via transistor |
| **Output** | PWM DAC | TIM (PF0) | PWM-based analog output |
| **Analog** | ADC input | PF6 | External ADC channel |
| **Debug** | JTAG-20 + SWD | JTAG/SWD | Full JTAG and SWD headers |
| **Expansion** | ATK Module header | UART+GPIO | GBC_RX/TX/KEY/LED |

### Board architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ATK-DNN647 (Base Board)              │
│  Ethernet · Audio · Cameras · Wireless · USB · CAN      │
│  RS232 · RS485 · Sensors · LEDs · Buttons · Buzzer      │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │          ATK-CNN647B (Core Module)              │    │
│  │     STM32N647 + HyperRAM + NORFlash + SD NAND   │    │
│  │     LTDC LCD · USB · UART · I2C · SWD           │    │
│  └──────────────┬──────────────────────────────────┘    │
│                  │ J5/J6 (160-pin board-to-board)        │
└──────────────────┴──────────────────────────────────────┘
```

### Documentation quick reference

All documentation is located under `docs/STM32N647/`.

#### Core references (start here)

| Document | Path | Description | Importance |
|----------|------|-------------|:----------:|
| Reference Manual | `08_STM32_Reference/rm0486-*.pdf` | Complete STM32N647/657 peripheral register descriptions | ★★★★★ |
| Cortex-M55 Programming Manual | `08_STM32_Reference/pm0273-*.pdf` | CPU core architecture, instruction set, Helium/MVE | ★★★★☆ |
| Getting Started (HW) | `08_STM32_Reference/an5967-*.pdf` | Hardware development guide, recommended components | ★★★★☆ |
| CubeN6 Getting Started | `08_STM32_Reference/um3249-*.pdf` | STM32CubeN6 toolchain usage guide | ★★★★☆ |
| Boot ROM Guide | `08_STM32_Reference/um3234-*.pdf` | Boot ROM behavior, boot modes, flash programming | ★★★☆☆ |
| Device Errata | `08_STM32_Reference/es0620-*.pdf` | Known silicon bugs and workarounds | ★★★☆☆ |

#### Hardware design

| Document | Path | Description | Importance |
|----------|------|-------------|:----------:|
| Core Board Schematic | `03_Schematics/ATK-CNN647B V1.0.pdf` | CNN647B core module schematic (11 sheets) | ★★★★★ |
| Core Board Pinout | `03_Schematics/ATK-CNN647B_Pinout.xlsx` | CNN647B pin assignments by peripheral | ★★★★★ |
| Dev Board Schematic | `03_Schematics/ATK-DNN647 V1.0.pdf` | DNN647 base board schematic (6 sheets) | ★★★★★ |
| Dev Board Pinout | `03_Schematics/ATK-DNN647_Pinout.xlsx` | DNN647 pin assignments by peripheral | ★★★★★ |
| MCU Datasheet | `07_Hardware/Datasheets/stm32n647x0.pdf` | Package, electrical specs, pin descriptions | ★★★★☆ |

#### Component datasheets (reference as needed)

| Component | File | Purpose |
|-----------|------|---------|
| ES8388 | `07_Hardware/Datasheets/ES8388.pdf` | Audio codec |
| YT8512C | `07_Hardware/Datasheets/YT8512C.pdf` | Ethernet PHY |
| QMI8658A | `07_Hardware/Datasheets/QMI8658A.pdf` | 6-axis IMU |
| QMC6308 | `07_Hardware/Datasheets/QMC6308.pdf` | Magnetometer |
| AP3216C | `07_Hardware/Datasheets/AP3216C.pdf` | Ambient light/proximity |
| W958D8NBYA5I | `07_Hardware/Datasheets/W958D8NBYA5I.pdf` | HyperRAM |
| MX25UM25645G | `07_Hardware/Datasheets/MX25UM25645G.pdf` | Octal NOR Flash |
| MKDV16GIL | `07_Hardware/Datasheets/MKDV16GIL-STPA.pdf` | SD NAND |
| CH340C | `07_Hardware/Datasheets/CH340C.pdf` | USB-UART bridge |
| LTK8002D | `07_Hardware/Datasheets/LTK8002D.pdf` | Speaker amplifier |

#### Example projects (43 BSP drivers + 61 examples)

Located at `04_Source_Code/SoftwarePackage/Projects/`. Grouped by category:

| Category | Examples | Key topics |
|----------|----------|------------|
| GPIO & Input | 01_LED, 02_Buzzer, 03_Button, 04_Button_EXTI, 11_TPAD | Basic I/O, interrupts, capacitive touch |
| Serial | 05_Serial, 16_USMART, 25_RS485, 26_FDCAN | UART, RS485, CAN bus |
| Timers | 08-10 (Basic/General/Advanced), 22_PWMDAC | Timer modes, PWM, input capture |
| Display | 12_OLED, 14_TFTLCD, 15_RGBLCD | OLED, TFT LCD (FMC), RGB LCD (LTDC) |
| Storage | 23_EEPROM, 37_SD_NAND, 38_SD_Card, 39_FatFs | I2C EEPROM, SD card, FAT filesystem |
| Sensors | 24_AP3216C, 27_Touch, 28_Remote, 29_DS18B20, 30_DHT11, 35_Sensor | Light, touch, IR, temperature |
| Motion | 31_QMI8658A, 32_QMC6308 | IMU, magnetometer |
| Camera | 43_Camera, 42_JPEG | OV5640/IMX335 capture, JPEG decode |
| Audio | 44_Music_Player, 45_Recorder, 46_SPDIF | WAV playback/record, S/PDIF input |
| Image/Video | 41_Picture_Show, 47_Video_Player | BMP/GIF/JPG display, MJPEG playback |
| USB | 52-56 | Mass storage, audio, virtual serial, host disk, host HID |
| RTOS | 57-60 (ThreadX) | Threads, semaphores, timers, message queues |
| Networking | 61_NetXDuo_TCP_Client | TCP/IP stack |
| AI | 991-995 | People detection, classification, segmentation, pose, hand landmarks |

#### Software tools

| Tool | Path | Purpose |
|------|------|---------|
| STM32CubeIDE | `06_Software/Applications/STM32CubeIDE/` | Eclipse-based IDE |
| STM32CubeMX | `06_Software/Applications/STM32CubeMX/` | Pin/clock/peripheral configuration & code generation |
| STM32CubeProgrammer | `06_Software/Applications/STM32CubeProgrammer/` | Flash programming tool |
| STM32CubeN6 Package | `06_Software/Applications/STM32CubeN6_Package/` | HAL/LL drivers + CMSIS for STM32N6 |
| STEdgeAI Core | `06_Software/Applications/STEdgeAI_Core/` | AI model optimization & deployment tool |
| CH340C Driver | `06_Software/Applications/CH340C_Driver/` | USB-UART driver for debug serial |

#### Middlewares

| Middleware | Path | Purpose |
|------------|------|---------|
| ThreadX | `04_Source_Code/.../Middlewares/THREADX/` | Azure RTOS real-time kernel |
| NetX Duo | `04_Source_Code/.../Middlewares/NETXDUO/` | TCP/IP networking stack |
| USBX | `04_Source_Code/.../Middlewares/USBX/` | USB host/device stack |
| FatFS | `04_Source_Code/.../Middlewares/FATFS/` | FAT filesystem |
| AI | `04_Source_Code/.../Middlewares/AI/` | NPU runtime libraries |
| Camera + ISP | `04_Source_Code/.../Middlewares/STM32_MW_CAMERA/`, `STM32_MW_ISP/` | Camera abstraction + image processing |
| Image Processing | `04_Source_Code/.../Middlewares/STM32_IMAGE_PROCESSING_LIBRARY/` | Resize, color conversion |
| Vision Models PP | `04_Source_Code/.../Middlewares/STM32_VISION_MODELS_PP/` | AI model pre/post-processing |
| ATKNCR | `04_Source_Code/.../Middlewares/ATKNCR/` | Handwriting recognition |

