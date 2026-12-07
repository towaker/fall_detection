# 基于视觉的独居老人摔倒检测与告警系统

> 大四《人工智能》课程设计
> 视觉输入 → YOLOv8-pose 提关键点 → 滑窗 LSTM + 几何融合打分 → 多帧状态机抑制误报 → 本地告警。
> 本地 Windows 跑通，网页端控制台可原样部署到腾讯云 CVM（无显示器 / 无摄像头 headless）。

---

## 一、环境准备

- Python **3.11**（推荐；3.10+ 均可）
- 有 NVIDIA 显卡可加速，无显卡用 CPU 也能跑（慢一些）
- Windows 11 本地开发；Ubuntu 22.04 云端部署

### 1. 建虚拟环境（初学者必做）

```bash
cd fall_detection
python -m venv .venv

# Windows 激活
.venv\Scripts\activate
# Linux / Mac 激活
source .venv/bin/activate
```

> **Windows 上虚拟环境目录请叫 `.venv`**：`run_web.bat` / `run_training.bat` 会找它
> （也兼容 `venv`）。Linux 不用 .bat，直接命令行启动，目录名随意。

### 2. 安装依赖

```bash
# 本地（含 PyQt5 GUI）
pip install -r requirements.txt

# 腾讯云 CVM（不含 GUI，先装系统库）
sudo apt-get update && sudo apt-get install -y python3-venv ffmpeg libgl1 libglib2.0-0
pip install -r requirements-cloud.txt
```

> ⚠️ **两份清单是二选一，不要都装**：
> `requirements.txt` = Windows / 本地开发（含 PyQt5 桌面 GUI）；
> `requirements-cloud.txt` = Linux 腾讯云 CVM（含 gunicorn、无 GUI）。
> Windows 上装 cloud 版会多装一个跑不起来的 gunicorn、又少了 PyQt5。
>
> `flask` 现在**是必需依赖**（网页端服务）。`pyqt5` 只有旧版桌面 GUI 需要，云端不用装。
> `torch` 默认 CPU 版；有 N 卡可换 CUDA 版，`config.yaml` 的 `device: auto` 会自动识别。
> 另外**创建 venv 之后必须先激活**，否则 `pip` 会装到系统全局 Python，运行时照样 `ModuleNotFoundError`。

### 3. 用 PyCharm 自动配置（可以一条命令都不敲）

PyCharm 能直接根据 `requirements.txt` 建虚拟环境并装好全部依赖：

1. **File → Open**，选中 `fall_detection` **这一层**目录打开（别选它的上一级，
   否则 PyCharm 在根目录找不到 `requirements.txt`，不会自动提示）。
2. 项目还没配解释器时，PyCharm 会弹提示
   **「Create a virtual environment using requirements.txt」** → 点它。
3. Location 保持项目根目录下的 `.venv`（新版本 "Project venv" 默认就是 `.venv`，
   正好和 `run_web.bat` 对上），Base interpreter 选 **Python 3.11** → OK。
   PyCharm 会自动建环境**并装完 `requirements.txt` 里的所有包**，`torch` 有几百 MB，
   右下角进度条走完再用，别以为卡死。

没弹提示时的两条备用路：

- 打开 `requirements.txt`，编辑器顶部出现黄色通知条 → 点 **Install requirements**；
- 或 `Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter
  → Virtualenv → New`，位置填 `.venv`，再回去点 Install requirements。

> 项目里有两份 requirements，PyCharm 默认只认 `requirements.txt`。若它误装了
> `requirements-cloud.txt`，去 `Settings → Tools → Python Integrated Tools →
> Package requirements file for SDK` 改回 `requirements.txt`。
> PyCharm 内置 Terminal 会自动激活当前项目的虚拟环境，在里面敲 `pip` 也不会装到全局。

**跑服务也不用 `.bat`**：`Run → Edit Configurations → + → Python`，
Script path 选 `serve.py`，Parameters 填 `--host 127.0.0.1 --port 8000`，
Interpreter 选刚建的 `.venv`，点运行后浏览器打开 `http://localhost:8000`。

> 严格说不是「零点击」：仍要确认一次创建解释器的弹窗，但**完全不用敲命令行**，
> 也不用手动激活虚拟环境。

---

## 二、数据（如已下载可跳过）

- **YOLOv8-pose 权重**：仓库**已自带** `yolov8n-pose.pt`（项目根目录），clone 完无需下载、
  也无需联网。**YOLOv8 不需要你自己训练**，官方 COCO 预训练权重就能提 17 个关键点；
  需要训练的是 LSTM 分类器，仓库也带了现成的 `model/weights/lstm_fall.pt`。
- **跌倒数据集**：仓库**不含**数据集（数 GB，已被 `.gitignore` 排除）。只有重新训练时才需要，
  按 `data_dir: "../datasets"` 放到仓库的**上一级**；只想做检测 / 演示可整章跳过。

---

## 三、三种运行方式

### A. 网页控制台（推荐，也是云端形态）

```bash
python serve.py --host 0.0.0.0 --port 8000
# 或：python webapp/app.py --port 8000
```

浏览器打开 `http://localhost:8000`（本机）或 `http://服务器IP:8000`（云端）。
Windows 也可以直接双击 **`run_web.bat`**。

页面布局：

- **上方左右两张卡片选择输入方式**：「实时摄像头」 / 「视频文件」，点卡片即切换，没有「切换输入」按钮。
- **控制条只有「开始检测」和「停止」**；「上传视频」按钮只放在视频卡片内部。
- 主区显示带骨架 / 检测框 / 状态叠加的画面，右侧是摔倒概率、LSTM 分项、几何分项、可见关键点数、推理帧率、告警记录。
- 下方是「检测参数」（改动自动写回 `config.yaml` 并重建在线会话）与「一键训练」模块。

浏览器采集逻辑：

| 输入方式 | 采集方 | 传给后端的时间轴 |
|---|---|---|
| 实时摄像头 | 浏览器 `getUserMedia` | 墙钟秒 |
| 视频文件 | 浏览器 `<video>` 播放 | `video.currentTime`（视频秒） |

> 视频必须用视频自身时间轴，否则 CPU 推理慢时状态机的「保持 N 秒」会脱离视频内容。
> 每帧压成 640px 宽 JPEG 上传，逐帧请求串行化，推理慢时不会积压队列。
>
> **重要**：浏览器的 `getUserMedia` 只在 **HTTPS 或 localhost** 下可用。
> 云端用 HTTP 访问时摄像头模式会被浏览器拒绝，请配好域名证书 / Nginx 反代，或改用视频文件模式。

### B. 旧版 PyQt5 桌面 GUI

```bash
python gui/app.py
python gui/app.py --source video --video ../datasets/UR_Fall/videos/fall-01-cam0.mp4
```

### C. 无头 CLI（批量 / 服务器脚本）

```bash
python infer_cli.py --video ../datasets/UR_Fall/videos/fall-01-cam0.mp4 --no-sound
# 输出 results/results.json（含 time_base / video_duration_sec）与 results/alerts.log
```

### 兼容的 HTTP 接口

| 路径 | 方法 | 说明 |
|---|---|---|
| `/api/health`, `/health` | GET | 设备 / 模型 / 权重就绪状态 |
| `/api/config` | GET/POST | 读取或修改检测参数 |
| `/api/reset` | POST | 开始一次新检测，清空状态机与滑窗 |
| `/api/frame` | POST | 上传一帧 JPEG，返回叠加画面 + 分数 + 状态 + 告警 |
| `/upload`, `/api/video/analyze` | POST | 上传整段视频，一次性返回离线报告 |
| `/api/train` | POST | 上传训练集 zip，启动后台训练 |
| `/api/train/status` | GET | 轮询训练进度 / 日志 / 指标（含 `cancel_requested`、`status=cancelled`） |
| `/api/train/cancel` | POST | 停止当前训练（协作式取消，不动线上权重） |
| `/api/notify/status` | GET | 企业微信推送通道状态（只露 Webhook key 后 4 位） |

### 报警推送到家属手机（企业微信群机器人）

确认摔倒后，除了本地弹窗 + 提示音 + 日志，还会把告警推送到家属手机。

**为什么选这个通道**：免费、无需实名认证、无需公众号认证，个人手机号就能注册企业微信；
一个 HTTPS POST 直连腾讯官方接口，告警内容不经过第三方推送平台；text 消息支持 `@所有人`，
家属手机是强提醒而不是静默通知。（PushPlus 自 2024-08-01 起强制实名且认证收费，已弃用。）

**开通步骤（约 3 分钟，只办一次）：**

1. 用个人手机号注册企业微信 `https://work.weixin.qq.com/`（不需要企业营业执照）
2. 建一个**内部群**（如「老人安全告警」）：家属需装企业微信并加入你注册的企业；
   把用个人微信的人直接拉进来会变成外部群，而**外部群不支持消息推送**
3. 群聊右上角「…」→ **「消息推送」**（v4.1.41 起「群机器人」已改名，5.x 叫「自定义消息推送」）
   → 添加 → 填名称保存 → **复制页面显示的 Webhook 地址**
   （形如 `https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx`，仅创建人可见）
4. **不要把地址写进 `config.yaml`**（它要提交到公开仓库）。复制
   `secrets.local.example.yaml` 为 `secrets.local.yaml`，填入真实地址：

```yaml
# secrets.local.yaml —— 已被 .gitignore 忽略，绝不上传
wecom_webhooks:
  - "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx"
```

`core/config.py` 的 `load_config()` 启动时会自动读它，注入环境变量
`FALLDET_WECOM_WEBHOOK`，`core/notifier.py` 再合并去重。
其余开关（`enabled` / `wecom_at_all` / `min_interval_seconds`）仍在 `config.yaml` 里改。

等价做法是直接设系统环境变量（**云端 CVM 推荐这种**）：

```bash
# Windows
set FALLDET_WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx
# Linux
export FALLDET_WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx
```

> ⚠️ Webhook 等于「往群里发消息的钥匙」，泄露后别人能用它发垃圾消息。
> 本仓库的 `config.yaml` 中 `wecom_webhooks` **恒为空列表**，
> 真实地址只放在本机 `secrets.local.yaml` 或环境变量里，**绝不提交到 GitHub**。
> 网页端 `/api/notify/status` 只显示 key 后 4 位，不会泄露完整地址。

**家属端怎么收**：消息落在企业微信群里，家属装企业微信 App 即可；也可在企业微信里开启
「微信接收消息」（微信插件），用普通微信接收群消息。不需要家属注册任何 token、不需要实名。

推送内容：`⚠️ 摔倒告警 · 请立即确认老人情况` + 时间 / 来源 / 状态 / 置信度 / 倒地时段，
并 `@所有人`。GUI、命令行 CLI、网页端三条链路共用同一个推送入口与去抖计数。

可靠性设计：

- **异步线程发送**：推送网络卡死也只影响推送本身，绝不阻塞检测主流程；
- **防轰炸去抖**：`min_interval_seconds` 内的重复告警只写日志不推送，防止遮挡抖动连环骚扰；
  60 秒间隔也天然满足官方「每个机器人 20 条/分钟」的频率上限；
- **失败可观测**：`GET /api/notify/status` 可查看每个群（key 后 4 位）的发送成功/失败次数
  与中文错误提示。常见码：`93000` webhook 无效 / 机器人被移除、`45009` 超频、`40058` 参数错误。

> 排查收不到消息：① Webhook 是否完整复制 ② 机器人是否还在群里 ③ 家属是否装了企业微信 /
> 开启微信接收 ④ `curl http://localhost:8000/api/notify/status` 看 fail 原因
> ⑤ 60 秒内的重复告警会被防轰炸去抖拦下（属正常）。
>
> 想换成钉钉群机器人（加签）或腾讯云短信/电话，接口层（`core/notifier.py`）已留好扩展点，
> 新增一个 notifier 类即可，防轰炸 / 异步 / 状态接口都不用改。

---

## 四、训练 LSTM

### 方式 1：网页「一键训练」（推荐）

页面最下方「一键训练」→ 上传训练集 zip → 点「开始训练」。后端自动完成：

```
解压校验 → YOLOv8-pose 抽关键点 → 滑窗切样本 → 训练 LSTM（早停）
→ 备份旧权重 lstm_fall.bak.<任务ID>.pt → 启用新权重 → 在线会话自动重载
```

zip 结构（两类都必须有，否则拒绝训练）：

```
trainset.zip
├── fall/   摔倒视频 *.mp4
└── adl/    日常活动视频 *.mp4

也支持文件名含 fall / adl，例如 fall-01.mp4、adl-01.mp4
```

前端每 2 秒轮询一次，实时显示阶段、进度、日志和验证集指标（Accuracy / Precision / Recall / F1 / FPR / 告警延迟）。
安全阀：解压防 ZipSlip、解压后 ≤ 2GB、视频 ≤ 300 个、上传 ≤ 1GB、同一时刻只允许一个训练任务。
训练特征**不做坐标归一化、不做关键点时序补全**，与推理端口径严格一致。

> **权重启用闸门**：小样本 + 少轮次很容易训出「永远预测不摔倒」的废模型（召回 = 0、F1 = 0）。
> 因此要求验证集 **F1 ≥ 0.30 且召回 > 0** 才替换线上权重；不达标时任务仍显示完成，
> 但会明确提示「新权重未启用，已保留原模型」，新权重文件留在 `results/webtrain/<任务ID>/lstm_new.pt` 备查。
> 想让训练真正生效，请保证每类至少 4 个视频、轮数 ≥ 50、隐藏层维度 64。

### 停止训练（安全取消）

点「停止训练」会先弹确认框，确认后调用 `POST /api/train/cancel`。
后端采用**协作式取消**：只置位 `threading.Event`，不强杀线程；
`data/extract_keypoints.py` 在「每个视频」「每一帧」边界、`model/train_lstm.py`
在「每个 epoch / batch」边界检查一次，因此最多再跑完当前一帧就退出（通常几秒）。

| 项目 | 停止后的结果 |
|---|---|
| 线上权重 `model/weights/lstm_fall.pt` | **完全不动**，不备份、不替换 |
| 在线推理会话 | 不重载，继续用原模型 |
| 任务状态 | `cancelled`（不是 `failed`；不写 error、不打印 traceback） |
| 上传的 `tmp*.zip` | 自动删除 |
| 已抽好的关键点 CSV / `dataset.npz` | 保留在任务目录，可排查或复用 |
| 「开始训练」按钮 | 后台收尾完成后恢复可用，可重新上传再训 |

> 进入「备份旧权重并启用新权重」之前还有最后一道取消检查点，不会出现
> 「刚点了停止、权重却被换掉」的竞态。
> 关浏览器 / 刷新页面**不会**停止训练（训练在服务器后台线程），必须点这个按钮。
> 命令行训练（`model/train_lstm.py`）不传取消信号，行为不变。

**大数据集注意（上百个视频时）**：

- **耗时主要在抽关键点**，不在 LSTM 本身。CPU 上 YOLOv8-pose 约 0.07 秒/帧，
  3.4 万帧约需 40 分钟；网页端阶段会显示「抽取关键点 (37/189)」实时进度，不是卡死。
  想快就放 GPU 云主机，或先用小子集试跑流程。
- **上传上限 1GB**（`webapp/app.py` 的 `MAX_UPLOAD`）；云端 Nginx 需同步
  `client_max_body_size 1024m;`，否则大 zip 会被 413 拦下。
- **别混太多相机视角**：本项目实测把 UR_Fall 与 GMDCSA24 合并后，小 LSTM（hidden=64）
  的 F1 反而从 0.86 降到 0.70 左右。数据来源差异越大越难拟合，先用单一来源跑通再逐步加。
- **类别比例**别太失衡（摔倒远多于日常会推高误报）；本项目以降误报为优先目标。
- **同一事件的多机位视频**可能被随机分到 train/val，造成指标虚高；样本划分是按「视频文件名」做的。
- 文件名重复（如 `fall/01.mp4` 与 `adl/01.mp4`）没问题，CSV 按相对路径保存，不会互相覆盖；
  标签由**直接父目录** `fall/` / `adl/` 决定。

### `results/webtrain/` 目录说明

每次网页训练都会在这里建一个以任务 ID（如 `20261110_220936_846`）命名的目录，
另外顶层还会出现上传临时文件：

| 路径 | 是什么 | 什么时候产生 / 删除 |
|---|---|---|
| `tmpXXXX.zip` | 浏览器上传的原始训练集压缩包 | 提交时产生；任务结束（成功 / 失败 / 取消）自动删除。**服务被强杀才会残留**，可直接删 |
| `<任务ID>/videos/` | 解压出来的原始视频，保留 `trainset/fall/`、`trainset/adl/` 结构 | 解压阶段产生；**不会自动删除**，方便排查或重跑 |
| `<任务ID>/keypoints/` | YOLOv8-pose 逐帧抽出的 CSV，一个视频一个，路径与 videos 对应 | 抽关键点阶段产生；取消时停在当前视频，已写完的 CSV 保留 |
| `<任务ID>/dataset.npz` | 滑窗切好的训练 / 验证样本 | 切窗阶段产生 |
| `<任务ID>/dataset_info.json` | 样本划分明细（训练 / 验证各用了哪些视频、窗口 / 步长） | 同上 |
| `<任务ID>/lstm_new.pt` | 本次训练产出的**候选权重** | 训练阶段产生；只有指标过闸门才会被复制到线上 |
| `model/weights/lstm_fall.bak.<任务ID>.pt` | 启用新权重前自动备份的旧权重 | 只在权重真被替换时产生；回滚时把它复制回 `lstm_fall.pt` |

任务目录**不会自动清理**：一个 189 视频 / 731MB 的训练集，解压后 `videos/` 约占 730MB，
加上 CSV 和样本，单任务约 1.5GB。确认不需要后手动删掉对应 `<任务ID>/` 目录即可，
删它**不影响**线上权重，也不影响正在运行的检测服务。

### 方式 2：命令行

```bash
python data/extract_keypoints.py --src ../datasets/UR_Fall/videos --dst ../datasets/UR_Fall/keypoints
python data/prepare_dataset.py --kp-dir ../datasets/UR_Fall/keypoints --out model/weights/dataset.npz
python model/train_lstm.py --data model/weights/dataset.npz --out model/weights/lstm_fall.pt --epochs 80 --hidden 64 --seed 42
```

或双击 `run_training.bat`。标签规则：文件名或直接父目录含 `fall` → 1，含 `adl` → 0；
train/val **按视频划分**，避免同一视频的窗口同时进训练集和验证集。

当前随仓库附带的 UR_Fall-only 稳定权重（固定 seed=42、hidden=64）：

| Accuracy | Precision | Recall | F1 | FPR | 混淆矩阵 |
|---|---|---|---|---|---|
| 0.8768 | 0.7647 | 0.8864 | 0.8211 | 0.1277 | TP=39 FP=12 TN=82 FN=5 |

> 实测把 GMDCSA24 并入后，小 LSTM 难以同时拟合两个相机视角，F1 反而降到 0.70 左右，
> 因此正式权重回退 UR_Fall-only；合并数据保留为 `model/weights/dataset_merged.npz` 供以后换大模型再试。

---

## 五、为什么「放在云上训练」有好处

| 收益 | 具体说明 |
|---|---|
| **算力弹性** | 本地 RTX4060 只能串行跑；云上可临时开 GPU / 高配 CPU 机型，抽关键点（最耗时的一步）和调参快几倍，训练完关机或降配，按量付费不长期占用本机。 |
| **数据集中** | 训练集、CSV 关键点、npz 样本、各版权重都留在服务器，不必在笔记本之间拷贝，也不会出现「本地能跑、别人复现不了」。 |
| **版本化与回滚** | 每次网页训练自动备份旧权重、保留任务 ID / 日志 / 验证指标，可对比哪一版权重 F1 更高、误报更低，出问题一键回退。 |
| **不占本地、可异步** | 训练在服务器后台线程执行，提交后可以关掉浏览器；本地笔记本不用整夜开着风扇。 |
| **训练与推理解耦又闭环** | 训练集上传 → 新权重启用 → 在线会话自动重载，同一个服务里完成「训练→上线→验证」，不用手工复制 `.pt` 文件。 |
| **多人协作 / 统一评测** | 同一套验证集划分和指标口径，同学/甲方用浏览器就能提交数据、看报告。 |

也要权衡清楚：

- **成本**：GPU 机型按小时计费，抽关键点是主要开销；小 LSTM 本身训练很快，多数情况下 CPU 机型够用。
- **上传带宽**：原始视频体积大，国内公网上传到 CVM 可能比训练本身还慢；建议先在本地裁短 / 降分辨率再打包。
- **隐私合规**：老人居家视频属敏感数据。本项目不接任何外部服务，但上线前应设置 `FALLDET_TOKEN`、开启 HTTPS、限制安全组来源 IP，并约定数据保留期限。
- **依赖与显存**：云端要装 `libgl1`/`libglib2.0-0` 才能让 OpenCV 导入；GPU 机型需匹配 CUDA 版 torch，显存不够就调小 `batch`。

> 本课程设计的现实建议：**数据量大、要反复调参时放云上跑；日常演示与小样本验证留本地**，
> 两边用同一份 `config.yaml` 和同一套脚本，避免环境差异。

---

## 六、腾讯云 CVM 部署步骤（headless）

**第一次上云先看这张表**（最容易翻车的几个点）：

| 环节 | 必须这么做 | 不这么做会怎样 |
|---|---|---|
| 购买 | 控制台 → 云服务器 CVM → 新建；**按量付费**、Ubuntu Server 22.04 LTS、2核4G 起、勾选「分配公网 IP」、登录方式选「设置密码」 | 包年白花钱 / Windows 跑不了 / 没公网 IP 连不上 |
| 登录 | 实例列表右侧「登录」→ **OrcaTerm 网页终端**（用户名 `root`），免装软件 | 新手配 SSH 密钥容易卡住 |
| 上传代码 | 打包时**排除 `.venv/`、`results/webtrain/`、`__pycache__`**（本地有上 GB 缓存）。仓库里已备好精简包 `../fall_detection_deploy.zip` | 上传几 GB，慢到卡死 |
| 模型权重 | `yolov8n-pose.pt` 必须在项目**根目录**，`model/weights/lstm_fall.pt` 一起传 | `core/config.py` 找不到 pose 权重就交给 ultralytics 去 GitHub 下载，国内 CVM 大概率超时 → 启动即 500 |
| 依赖 | `apt install libgl1 libglib2.0-0`；pip 走 `https://mirrors.cloud.tencent.com/pypi/simple`；torch 装 CPU 版 | `import cv2` 报 `libGL.so.1`；pip 拖 2~3GB CUDA 依赖 |
| 后台运行 | `gunicorn -w 1 --timeout 300`，**必须 1 个 worker** | 训练状态与取消信号在进程内存里，多 worker 各跑各的、进度乱跳 |
| 摄像头 | HTTP 下 `getUserMedia` 被禁：先用「视频文件」模式，或本机 `ssh -L 8000:127.0.0.1:8000 root@IP` 后访问 `http://localhost:8000`（免域名免备案） | 摄像头打不开，误以为服务坏了 |
| 省钱 | 用完控制台关机并选「关机不收费」；云盘 / 公网 IP 仍计费，结束就销毁实例 | 账单一直跑 |

⚠️ CPU 云主机跑 YOLOv8-pose 抽关键点通常**比本地 RTX4060 更慢**（189 个视频 / 3.4 万帧约 40 分钟以上）。
上云的价值是「不占本机、浏览器随时访问、训练挂后台、权重集中管理」，**不是加速**；真要加速得买 GPU 机型。
第一次建议先用 20 个视频的小子集跑通全流程。

```bash
# 1) 上传项目（本地执行）
#     scp -r fall_detection root@服务器IP:/opt/

# 2) 服务器装环境与依赖
cd /opt/fall_detection
python3 -m venv venv && source venv/bin/activate
sudo apt-get install -y ffmpeg libgl1 libglib2.0-0
pip install -r requirements-cloud.txt

# 3) 上传模型文件：yolov8n-pose.pt、model/weights/lstm_fall.pt

# 4) 设置访问口令（强烈建议）
export FALLDET_TOKEN='换成一个长一点的口令'

# 5) 前台试跑
python serve.py --host 0.0.0.0 --port 8000

# 6) 正式后台运行（gunicorn，多 worker 各自独立，建议先只用 1 个 worker 避免显存争用）
gunicorn -w 1 -b 0.0.0.0:8000 --timeout 180 "webapp.app:build_app()"
```

> `webapp.app:build_app()` 是无参工厂，读取默认 `config.yaml`。
> 若用 systemd，把 `FALLDET_TOKEN` 写进 `Environment=`，并配 `WorkingDirectory=/opt/fall_detection`。

安全组只放行 8000（或交给 Nginx 反代 443）。**HTTPS 是摄像头模式的前提**，Nginx 反代示例：

```nginx
server {
    listen 443 ssl;
    server_name your.domain.com;
    ssl_certificate     /etc/ssl/your.crt;
    ssl_certificate_key /etc/ssl/your.key;
    client_max_body_size 1024m;      # 允许上传训练集 zip（与服务端 MAX_UPLOAD 一致）
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_read_timeout 300s;
        proxy_set_header Host $host;
    }
}
```

网页端设置 `FALLDET_TOKEN` 后，页面右上角会出现「访问口令」输入框，填一次即可（存浏览器本地），
所有 `/api/*` 请求自动带 `X-Auth-Token`。命令行调用示例：

```bash
curl -H "X-Auth-Token: 你的口令" http://服务器IP:8000/api/config
curl -H "X-Auth-Token: 你的口令" -F "video=@test.mp4" http://服务器IP:8000/upload
```

---

## 七、配置文件速查（config.yaml）

| 参数 | 含义 | 当前值 |
|---|---|---|
| `device` | auto / cuda / cpu | auto |
| `pose_model` | YOLOv8-pose 权重（可换自训） | yolov8n-pose.pt |
| `lstm_weights` | LSTM 权重 | model/weights/lstm_fall.pt |
| `window_size` / `stride` | 滑窗大小 / 步长 | 30 / 15 |
| `fall_threshold` | 疑似摔倒概率阈值 | 0.55 |
| `alert_hold_seconds` | 倒地静止持续 ≥ 此秒数才告警 | 2.0 |
| `recover_frames` / `max_missing_frames` | 复位帧数 / 判定人离开画面 | 5 / 8 |
| `drop_gate_enabled` | 骤降沿闸门（按要求关闭，代码保留） | false |
| `use_geometric` | LSTM + 几何融合 `max(LSTM, 几何)` | true |
| `geo_use_torso` / `geo_tilt_thresh` | 躯干倾角判据 / 阈值 | true / 0.45 |
| `geo_head_hip_thresh` | 头髋相对高度阈值 | 0.18 |
| `kpt_smooth_enabled` / `kpt_smooth_max_age` | 关键点时序补全 / 最多借几帧 | true / 5 |
| `kpt_min_conf` | 低于此置信度视为不可见 | 0.15 |
| `geo_use_box_fallback` | 关键点不足时用 YOLO 检测框兜底 | true |
| `score_smooth` | 分数 EMA 平滑（0=关闭） | 0.0 |
| `notify.enabled` / `min_interval_seconds` | 企业微信推送开关 / 防轰炸间隔 | true / 60 |
| `notify.wecom_webhooks` | 群机器人 Webhook 列表（或环境变量 `FALLDET_WECOM_WEBHOOK`） | 空 |
| `notify.wecom_at_all` / `wecom_at_mobiles` | @所有人 / @指定手机号 | true / 空 |

> 新增 YAML 参数时，**必须同步在 `core/config.py` 的 `Config` dataclass 里加同名字段**，
> 否则 `load_config()` 会把它忽略掉（它只填充已有属性）。

---

## 八、常见问题

- **`ModuleNotFoundError: No module named 'ultralytics'`** → 没激活虚拟环境或没装依赖。
- **`ImportError: libGL.so.1`** → 云端缺系统库，`apt install -y libgl1 libglib2.0-0`。
- **云端摄像头打不开** → 浏览器只在 HTTPS / localhost 下允许 `getUserMedia`；配证书或改用视频文件模式。
- **GUI 黑屏/打不开** → 确认装了 pyqt5；服务器无显示器请用网页端或 `infer_cli.py`。
- **画面上中文变成问号** → 叠加层用 OpenCV 的 Hershey 字体，只画 ASCII（`STANDING/FALLING/LYING`），中文状态由网页渲染，这是正常设计。
- **倒地但概率只有 0.1** → LSTM 只见过 UR_Fall 的相机，保持 `use_geometric: true` 用几何融合兜底。
- **背对镜头 / 身体出画检测不到人** → 已启用关键点时序补全 + 检测框兜底；可调低 `kpt_min_conf`、调大 `kpt_smooth_max_age`。
- **误报多** → 调大 `alert_hold_seconds` / `fall_threshold`，或调高 `geo_tilt_thresh`；用真实 LSTM 权重通常比纯几何更稳。
- **家属收不到推送** → 先查 `GET /api/notify/status`：Webhook 无效 / 机器人被移除会报 `93000`；
  再查家属是否装了企业微信（或开启"微信接收消息"）、Webhook 是否完整复制；
  60 秒内的重复告警会被防轰炸去抖拦下（属正常）。
- **视频能检测、摄像头不行（或反之）** → 检查时间轴：视频用帧号/fps，摄像头用墙钟；网页端已按输入方式自动切换。

---

## 九、目录结构

```
fall_detection/
├── config.yaml                 # 所有可调参数（公开模板，Webhook 恒为空）
├── secrets.local.example.yaml  # 本机私密配置模板
├── .gitignore                  # 忽略 .venv/results/密钥/缓存
├── requirements.txt            # 本地依赖（含 PyQt5）
├── requirements-cloud.txt      # 腾讯云 headless 依赖
├── run_web.bat                 # Windows 一键启动网页端
├── run_training.bat            # Windows 一键命令行训练
├── data/
│   ├── extract_keypoints.py    # YOLOv8-pose 提点 → CSV
│   └── prepare_dataset.py      # 滑窗 + 粗标签 → npz
├── core/                       # 纯 Python 核心（无 GUI，云端可跑）
│   ├── config.py / pose_detector.py / kpt_smoother.py
│   ├── sliding_window.py / lstm_model.py / fall_classifier.py
│   ├── state_machine.py / alert.py
│   └── notifier.py             # 企业微信群机器人推送（家属告警）
├── model/
│   ├── train_lstm.py           # 训练 + 评估（返回指标供网页展示）
│   └── weights/                # lstm_fall.pt / dataset*.npz / 训练日志
├── webapp/                     # 网页端（云端主形态）
│   ├── app.py                  # Flask 路由、鉴权、配置热更新
│   ├── runtime.py              # 每会话独立的检测器/分类器/状态机
│   ├── train_service.py        # 一键训练后台服务
│   ├── templates/index.html    # 页面
│   └── static/style.css, app.js
├── gui/app.py                  # 旧版 PyQt5 双模式界面
├── infer_cli.py                # 无头推理入口
├── serve.py                    # 服务统一入口（薄封装）
└── docs/需求设计文档.md        # 需求与设计说明
```

---

## 十、Git 仓库与密钥安全

公开仓库：<https://github.com/towaker/fall_detection>

**克隆之后立刻能跑**：仓库里带了 `config.yaml`、`yolov8n-pose.pt`（姿态权重）
和 `model/weights/lstm_fall.pt`（训练好的 LSTM），装完依赖直接 `python serve.py` 即可，
不需要重新训练，也不需要联网下载权重。

**故意不进仓库的东西**（见 `.gitignore`）：

| 排除项 | 原因 |
| --- | --- |
| `secrets.local.yaml` / `.env` | 真实企业微信 Webhook，等于往群里发消息的钥匙 |
| `.venv/` | 约 1.9GB 虚拟环境，用 `requirements.txt` 重建 |
| `results/` | 约 2.7GB 推理结果和网页训练产物 |
| `datasets/` / `*.zip` | 数 GB 公开数据集，请自行下载 |
| `__pycache__/` / `.idea/` / `*.bak.*.pt` | 缓存、IDE 配置、训练备份 |

**本机继续用真实告警**：把 `secrets.local.example.yaml` 复制为 `secrets.local.yaml`，
填入自己的 Webhook（格式见第四章）。`load_config()` 会自动注入，网页上改参数写回
`config.yaml` 不会被它覆盖。

> 如果曾经把 Webhook 提交进过历史，光删文件没用 —— 要去企业微信群把机器人删掉重建，
> 换一把新钥匙。本仓库从首次提交起就是脱敏的。

---

## 十一、别人 clone 之后需要手动改什么

**先说结论：只想跑起来看效果，只需要装依赖 + 改 1 个文件；想收手机告警，再加 1 个文件。**
仓库里没有硬编码盘符 / 绝对路径，权重也都带齐了，不用改任何 Python 源码。

| # | 项目 | 必改？ | 具体动作 | 不做会怎样 |
| --- | --- | --- | --- | --- |
| 1 | Python 3.11 + 虚拟环境 | ✅ 必做 | `python -m venv .venv`，Windows 用这个名字（`.bat` 会找它） | `run_web.bat` 报「没找到虚拟环境」 |
| 2 | 依赖（**两份清单二选一**） | ✅ 必做 | **先激活 venv**，再本地 `pip install -r requirements.txt` / 云端 `pip install -r requirements-cloud.txt`，别都装 | 缺 torch/ultralytics/flask 启动即报错；漏了激活会装到全局 Python |
| 3 | `secrets.local.yaml` | ⭕ 想收手机告警才要 | 复制 `secrets.local.example.yaml` → `secrets.local.yaml`，填**自己**的企业微信群 Webhook；或设环境变量 `FALLDET_WECOM_WEBHOOK` | 只剩本地日志 / 提示音 / 弹窗，家属手机收不到 |
| 4 | 摄像头 / 视频路径 | ⭕ 用 GUI、CLI 才要 | 改 `config.yaml` 的 `camera_index`（多摄像头时选编号）、`source`、`video_path` | 默认 `camera:0` 打开错的/不存在的摄像头 |
| 5 | 数据集 | ⭕ 只有重新训练才要 | 下载 UR_Fall 放到 `../datasets/UR_Fall/videos`，或在网页端上传自己的 `trainset.zip` | `run_training.bat` 第 1 步失败；**不影响检测** |
| 6 | `data_dir` | ❌ 一般不用 | 默认值 `"../datasets"` 指仓库上一级；仅当换数据集位置时才改 | 不影响推理（权重在仓库根目录） |
| 7 | `FALLDET_TOKEN` | ⭕ 公网部署才要 | 启动前设环境变量；前端所有 API 请求带 `X-Auth-Token` | 不鉴权，任何人都能访问你的控制台 |
| 8 | HTTPS / 域名 | ⭕ 公网用摄像头才要 | 配 Nginx + 证书，或用 `ssh -L 8000:127.0.0.1:8000` 端口转发 | 浏览器禁止非 HTTPS 页面调用 `getUserMedia`，摄像头打不开 |
| 9 | `pose_model` / `lstm_weights` | ❌ 不用 | 两个权重都在仓库里 | 无需下载、无需重训，clone 完直接出结果 |

> 用 PyCharm 的话，上面第 1、2 步可以合并成一次点击，见「一、3. 用 PyCharm 自动配置」。

**按场景抄命令**：

```bash
# 场景 A：Windows 本地看效果（最省事）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
run_web.bat                          # 浏览器打开 http://localhost:8000

# 场景 B：Linux / 腾讯云 CVM
python3 -m venv .venv && source .venv/bin/activate
sudo apt-get install -y python3-venv ffmpeg libgl1 libglib2.0-0
pip install -r requirements-cloud.txt
FALLDET_TOKEN=自定义口令 FALLDET_WECOM_WEBHOOK=自己的Webhook \
  gunicorn -w 1 -b 127.0.0.1:8000 'webapp.app:build_app()'
```

**几个容易踩的点**：

- `run_web.bat` / `run_training.bat` 是 **Windows 专用**，Linux 直接用上面场景 B 的命令。
- `gunicorn` 必须 `-w 1`：训练任务的进度和取消信号存在进程内存里，多 worker 会状态分裂。
- `results/` 不用手动建，`load_config()` 会自动创建。
- `.gitignore` 排除了 `datasets/` 和所有 `*.zip`，所以 `trainset.zip` 要自己准备。
- 网页端「上传视频」和「一键训练」不需要改任何配置，直接在页面上操作。
