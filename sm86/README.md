# sm86 启动套件（RTX 30 系 12GB 单卡）

三个一键启动脚本 + 对应配置，面向 sm_86（RTX 3060 / 3080 / 3080 Ti 等 Ampere 12GB 卡）的
Qwen4-35B-A3B GSQ-RCO 量化组合。本目录只存在于 `sm86-kit` 分支，不参与向上游的 PR。

## 前置条件

1. 按仓库根 `setup.sh`（或 `terminal/setup.py`）完成引擎构建：需要 `build/strata`，
   视觉功能另需 `build-vision/bin/strata-vision`。
2. Python 环境：默认用 `terminal/.venv/bin/python`（setup 生成）；在别处时用环境变量覆盖：
   `STRATA_PYTHON=/path/to/python bash sm86/run-...sh`。
3. 模型文件**不在本仓库内**，需自行从模型发布方获取，并按下表摆好（相对仓库根，符号链接即可）：

| 路径 | 内容 |
|---|---|
| `qwen4-gsq/` | IQ3_XXS 模型目录：`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf`、`dflash2-q4_0-sel4.pack`、`expert-profile-40x256.bin`、`qwen4-35b-a3b-cvec-nht.gguf`、`mmproj-F16.gguf`、`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`、`ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` |
| `qwen4-gsq-iq2/` | IQ2_S 模型目录：`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-trunk40.gguf`、`pack/`（含 tokenizer）、`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` |
| `packs/qwen4-gsq-iq3xxs/` | IQ3_XXS 的 pack（`tools/iq_pack.py` 从 trunk40.gguf 生成，或走 setup 流程；含 tokenizer） |

## 用法

```bash
bash sm86/run-RTX3xxx-iq3_xss-ngq80-ram.sh     # IQ3_XXS + Q8_0 n-gram（PLE 入 RAM）
bash sm86/run-RTX3xxx-iq3_xss-ngiq4-ram.sh     # IQ3_XXS + IQ4_NL n-gram（融合 down，prefill 更快）
bash sm86/run-RTX3xxx-iq2_s-ngq80-ram.sh       # IQ2_S（体积最小，IQ1_S gate/up kernel）
bash sm86/run-RTX3xxx-iq3_xss-ngq80-ram.sh --stop   # 停服（任一脚本的 --stop 只停自己那个配置）
```

服务端口 8080，OpenAI 兼容接口：`curl http://127.0.0.1:8080/v1/models`。
脚本可重复执行：已在运行时直接提示 PID，不会重复起服。

## 安全提示

两个 IQ3_XXS 配置绑定 `"host": "0.0.0.0"` 且未设置 `"api_key"`：同一局域网内的任何设备
都能直接调用这个（默认带控制向量的解禁）模型。server 启动时会对非回环地址打印一次
WARNING，但**不会阻止运行**。要收紧，二选一：

- 在对应 config 里加 `"api_key": "<随机密钥>"`；
- 或把 `"host"` 改回 `"127.0.0.1"`（IQ2_S 配置即如此，仅本机可访问）。

仅在受信任的内网环境保留 `0.0.0.0`。

## 实测参考（RTX 3060 12GB，28 SM，2026-12-08，引擎 0.1.75.2）

| 组合 | prefill（988 tok 提示） | decode | 备注 |
|---|---|---|---|
| IQ3_XXS ngq80 | ~1576 tok/s | ~102–126 tok/s | dflash2 投机解码 |
| IQ3_XXS ngiq4 | ~1618 tok/s | ~106–127 tok/s | IQ4_NL n-gram |
| IQ2_S | ~1555 tok/s | ~107 tok/s | 34/40 层融合 + 3 int8 + 3 FP16 |

sm_86 的 sh9 / nt512 / gdn-bv8 加速开关按 SM 数 ≥68 门控，28 SM 的 3060 上自动不启用；
换 3080 Ti（80 SM）后自动生效，无需改配置。