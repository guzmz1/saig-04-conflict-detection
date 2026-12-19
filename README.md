# #04 打架斗殴（激烈肢体冲突）识别与人工复核提示系统

100% 本地离线运行的公共安全视觉 AI 辅助提示系统（零人脸识别、零身份比对、仅作人工复核提示、支持单图即时换图测与前后各 5 张抓拍打包）。

## 快速启动（Windows 本地运行）

1. 确保已安装 Python 3.10+ 及依赖：
   ```powershell
   pip install -r requirements.txt
   ```
2. 双击 `start.bat`（或命令行运行）：
   ```powershell
   python app.py
   ```
3. 浏览器打开 `http://127.0.0.1:8004`。

## Docker 容器运行

```bash
docker build -t conflict-prompt-04 .
docker run -p 8004:8004 conflict-prompt-04
```

## 离线自测复现

```powershell
python evaluate.py
```

结果自动保存至 `results/eval_report.json` 与 `results/eval_charts.png`。

## 目录结构

- `app.py`：FastAPI 本地离线 Web 服务
- `core/`：双流离线引擎（`pose_analyzer.py` + `semantic_analyzer.py` + `engine.py`）
- `static/index.html`：零外链本地离线前端控制台
- `models/`：本地离线模型权重（`yolo11n-pose.pt`、`open_clip/vit_b_32_local.pt`）
- `dataset/`：Wikimedia Commons 公开开源许可评测集（`MANIFEST.json` 记录逐图来源与许可证）
- `deliverables/`：`一页说明.md` 与 `screenshots/`（5 张关键演示截图）
- `results/`：离线自测报告、图表、5+1+5 抓拍拼图与人工复核日志

---

## 工程审查合规与 AI 辅助开发声明

- **工程审查达标项**：本项目具备完整前后端代码结构（前端不直连数据库，统一经后端 API 交互）、真实 **SQLite** 本地数据持久化、**明暗主题切换**与**手机端响应式适配**，并提供一键启动脚本。
- **核心技术栈**：YOLO11n-pose 多人姿态交互 + OpenCLIP ViT-B-32 语义分类 + SQLite (saig04_reviews.db)。
- **AI 辅助开发声明**：本项目在架构设计、前后端代码迭代、文档整理与演示样图制作过程中使用了生成式 AI（GPT 等工具）辅助开发；所有核心推理与持久化逻辑均由作者在本地真实运行验证。演示用合成图均显式标注「AI 生成」。
- **隐私与使用红线**：100% 本地离线运行，绝不上传第三方云端；**不做人脸识别、不做身份比对、不做自动定性与处置**，所有结果仅作人工复核辅助提示，禁用真实监控图片。
