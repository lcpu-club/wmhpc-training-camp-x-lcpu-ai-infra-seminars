# assignment01 自动评测配置

本目录是 [seminars-infra-judger](https://github.com/lcpu-club/seminars-infra-judger)
评测 assignment01 时使用的配置与脚本。评测流程：

1. 评测容器以官方 assignment01 为基准建工作树，仅把
   `student_files.txt` 白名单内的学生文件覆盖进去
   （学生对 `tests/`、`conftest.py`、`Makefile` 的改动不生效）；
2. `WMHPC_GRADING=1` 下跑 `pytest --json-report`（附加 `pytest_flags`
   里的参数）→ `report.json`；
3. `grade_cuda.sh` 按 `cuda_targets.txt` 逐目标编译运行，退出码定通过与否
   （`common.h` 约定：退出码只表达正确性，性能不影响判定）；压轴 2.9
   走 `judge_saxpy.sh`，7 个测试点给部分分 → `cuda_report.json`；
4. judger 的 `wmhpc1` adapter 合并两份报告：pytest 每个测试权重 1，
   CUDA 条目按配置权重，总分 = 加权得分率 × 100。

## 计分范围

- 自动计分：pytest 全部必做测试 + `cuda_targets.txt` 列出的 CUDA 目标 + saxpy。
- 不自动计分：概念题/填表题/实验观察题（无判测载体），以及选做题
  （1.6 simt_sim、7.8 triton softmax、Bonus matmul，见 `pytest_flags`）。

## 本地试跑

在有卡机器的 assignment01 目录下：

```bash
WMHPC_GRADING=1 python -m pytest --json-report --json-report-file=report.json \
    $(grep -v '^#' grading/pytest_flags)
bash grading/grade_cuda.sh /tmp
```

## 调整评分

- 增删 CUDA 计分目标或改权重：改 `cuda_targets.txt`；
- 调整 pytest 计分范围：改 `pytest_flags`（如取消选做题的 `--ignore`）；
- 新增学生可提交文件：改 `student_files.txt`。

改动本目录即可生效（评测机挂载的是课程仓库的 checkout），不需要改 judger 或重建镜像。
