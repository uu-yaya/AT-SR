# P7 联合合成校样

本项从一份已独立锁定的 P6 联合合成评分回执复核表 59(a)、图 17 和图 20，交付可编辑源、两种整页预览及校验记录。它不接受专用单表签收、正式实测或任意 TeX。展示编号由学校类文件在校样中独立生成。真实论文、纸质验收和研究结论不在本项范围。

## 在干净检出中准备环境

- Python 3.11 和项目锁定的离线 uv 缓存。首次安装前按 [上游源码说明](../../models/mpgcn/INTEGRATION.md)准备 25 份源码。MPGCN_CHECKOUT 指含指定提交的本地上游 Git 检出。若已安装且已核对过 25 份指纹，可省去取源码步骤。无需模型权重或样本。
- 校样使用已核对的学校 LaTeX 模板目录 SCHOOL。仅读取 SZUthesis.cls、gbt7714.sty、gbt7714-numerical.bst、SimHei.ttf、SimHei-Bold.ttf、KaiTi.ttf、SimSun.ttf、STZhongsong.ttf、HuaWenXingKai.ttf。系统须已有 Times New Roman、Arial、Courier New 和学校模板所需的中文字体与宏包。可用 ATSR_ARIAL 指定同版 Arial 文件。PATH 中需有 xelatex，试排按 TeX Live 2026 核过。
- 绘图环境单独安装同一 uv.lock，子进程检查解释器前缀、代码、Matplotlib 3.11.2 和 NumPy 1.26.4。校样回读另用仅需 PyMuPDF 1.26.6 的 Python，下面的 WHEELS 指含匹配平台安装包的离线目录。已有该版校样环境时，可跳过建立 reader 的两行，直接把 PROOF_PY 指向其 Python。不要把额外依赖写入实验锁。
- P6_RECEIPT 和 P6_PIN 分别是联合评分 verification.json 路径与早先独立记录的摘要。必须保留同批预测封存、关联文件和合成绑定。若封存已搬迁，在出包命令末尾追加 --seal "$SEAL" --binding "$BINDING"。使用规范路径，输出位于来源、模板和旧包之外。

~~~sh
python3 -m utils.prepare.mpgcn.prepare_source --checkout "$MPGCN_CHECKOUT"
uv sync --locked --offline
export RUN="$(cd "$(mktemp -d)" && pwd -P)"
UV_PROJECT_ENVIRONMENT="$RUN/draw" uv sync --locked --offline
uv venv --python 3.11 --offline "$RUN/reader"
uv pip install --offline --no-index --find-links "$WHEELS" \
  --python "$RUN/reader/bin/python" 'PyMuPDF==1.26.6'
export PROOF_PY="$RUN/reader/bin/python"
export ATSR_FONT_DIR="$SCHOOL"
~~~

## 出包与候选层反例

项目根目录下执行。脚本转发到 atsr-score --verify-presentation-package。首条用前四个完整条件演练续表，省略 --split-after 4 即按单页排表。第二条在复核真实签收内容后，仅在合成候选层移去所有可入选案例，验证图号、计数和引用。保留原母集及选例记录，layout.json 中 fixture 为 empty-candidate-test。此项只验编排，不能用它声称 P6 评分没有合格例。对应归档缺轮、缺文件或损坏均应阻断。

~~~sh
sh experiments/guides/package-verify.sh "$P6_RECEIPT" "$P6_PIN" "$SCHOOL" \
  "$RUN/draw/bin/python" "$PROOF_PY" "$RUN/out" --split-after 4
sh experiments/guides/package-verify.sh "$P6_RECEIPT" "$P6_PIN" "$SCHOOL" \
  "$RUN/draw/bin/python" "$PROOF_PY" "$RUN/out" --empty-candidates
~~~

程序从封存逐项复算，核共同来源、片段、模板、标签、重叠预测及 C5 各轮，再让绘图子进程读取已验明细。绘图环境使用相同项目代码，导入依赖不代表调用模型。校样在临时目录复制学校类文件、字体及排版资源，禁止 shell escape，XeLaTeX 运行三遍。未执行上游预测、修复、评分或论文主稿编译。

## 读回和恢复

每次新建 demo/Verify 下的独立目录。started.json 是启动记录。成功打印 verification.json 路径，和同级 bundle 一起保管。logs 供排错，不属于已封存版面。失败保留 failure.json、日志和可用的中间件。强制终止可能仅留启动记录和未完成文件，缺成功回执不得使用。

| 相对 bundle 的位置 | 可复验内容 |
| --- | --- |
| layout.json、body.tex、proof.tex | 每项唯一稳定标识、独立图表序号、物理页、首引和计数。省略项没有图序和引用 |
| recognition-main | 未舍入明细、原表、分段原生三线表、双语题注和 36 个数值格。逐轮配对后显示到三位小数，舍入为零时不显示符号 |
| confusion-c5 | 同批明细、双语题注、SVG、PDF 和 192 个格子的读数与颜色。核图例和全精度最高误判格，显示相同不代表原值相同 |
| repair-predictions | 入排、位移、同帧索引和图源。无例仅保留证据和省略说明。单例不保留另一例的编号 |
| proof | 学校类文件编译的 PDF、辅助文件、日志、彩色和灰度整页、readings.json。自动核 148 mm 版心、147 mm 成品、字号字体、页内文字和格内位置 |

出包时在包外单独登记 verification.json 的 SHA-256。复核与恢复必须从该记录取值，不能临时用待核文件自证。将旧包移到新位置时保持内部相对路径。以下命令仅查旧包或完整复制，不调用绘图、编译或评分。ATSR_PROOF_RECEIPT 和 ATSR_PROOF_SHA256 指此前保存的包回执和摘要。

~~~sh
.venv/bin/atsr-score --verify-presentation-package --output-root "$RUN/check" \
  --check "$ATSR_PROOF_RECEIPT" --check-sha256 "$ATSR_PROOF_SHA256"
.venv/bin/atsr-score --verify-presentation-package --output-root "$RUN/recovered" \
  --recover "$ATSR_PROOF_RECEIPT" --recover-sha256 "$ATSR_PROOF_SHA256"
.venv/bin/python -m unittest discover -s tests -p test_presentation_package.py -v
~~~

--check 成功返回 checked.json。--recover 从上次完整包复制到新目录，核全部文件并记录 recovered_from。若仅余损坏包，应从原 P6 独立签收重新出包。重建时编译日志的本地时间可能变化，和原样恢复分开记录。自动核验只覆盖版面、文字、读数和文件一致性。仍须目检灰度辨识、遮挡和案例对应。回执中 visual 保持 pending，thesis 与 printing 保持 not_run。

## 故障复验与接入

对完整包的独立副本改旧统计值、替换新题注、移去一张图或多放同名旧稿，保留原独立摘要。--check 应指出对应相对路径，--recover 同样拒收。把 ATSR_FONT_DIR 指到空目录重建应在绘图阶段失败。取图后向本次运行发出中断，未完成目录无可用成功回执。随后仅从原完整包恢复，逐文件复核摘要。提供已锁定的包环境变量后，单测会真实移动、破坏、校验和恢复一份临时副本。

通用编排用 presentation_bundle.record 登记类型、标识、完整分页或省略依据，layout 分别编号，body 按实际页生成引用源的引入顺序。增项应增加固定的同源复算、绘图和版面回读适配。presentation_package.inventory 和 compare 校验任意一套登记文件，validate_bundle 核完整页和来源，同批识别三项另做专项核对。外部清单不能指定 Python 模块、脚本或 TeX。
