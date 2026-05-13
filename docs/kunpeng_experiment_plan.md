# Kunpeng 920 卷积优化实验工作计划与执行指令

## 1. 当前完成情况判断

本仓库已经具备从基础卷积到部分高级实验的代码基础：

| 目标 | 当前状态 | 仓库依据 | 下一步重点 |
| --- | --- | --- | --- |
| G3 多核并行优化 | 已有 OpenMP 版本，并已固定测试 1、2、4、8、16、32 线程；但现有结果显示 OpenMP 只识别到 4 个可用处理器，和当前 32 vCPU 实验环境不一致。 | `kunpeng_conv_opt/src/openmp_conv.c` 中 `threads[6] = {1, 2, 4, 8, 16, 32}`，结果文件已有 speedup 表。 | 在 32 vCPU 机器上重新编译运行，明确记录每个线程数的运行时间、加速比、并行效率。 |
| G4 线程亲和性实验 | 尚未看到独立结果文件；需要使用 `taskset` 和 OpenMP 绑定策略做对照。 | 现有结果目录没有 taskset/perf 亲和性数据。 | 增加不同 CPU 绑定范围，采集运行时间、cpu-migrations、cache-misses 的稳定性。 |
| G5 SIMD 向量化优化 | 已有 ARM NEON inline assembly 版本，使用 `ld1`、`fmul`、`faddp` 等指令完成 3x3 卷积中的向量乘加。 | `kunpeng_conv_opt/src/convolve.c` 和 `kunpeng_conv_opt/src/harris_compare.c` 已包含 NEON 汇编。 | 在 ARM 机器上重新编译 scalar/SIMD 对比程序，补充 perf 指标和正确性对比。 |
| G6 应用：角点检测 | 已有基于 Sobel + Harris 的小尺寸验证程序，包含梯度计算、Gaussian 平滑、Harris 响应、非极大值抑制。 | `kunpeng_conv_opt/src/harris_compare.c` 已有完整流程。 | 先完成可复现实验；如时间允许，将 15x15 demo 扩展到更大图像或 PGM 输入。 |
| G7 性能计数器分析 | 尚未看到统一 perf 结果文件；需要系统采集 cycles、instructions、cache-references、cache-misses、cpu-migrations。 | 现有 `results/` 主要是运行时间结果。 | 对 G3、G4、G5、G6 的关键命令统一加 `perf stat`，保存原始日志。 |

## 2. 推荐目录与结果命名

所有命令建议在仓库根目录执行：

```bash
cd /workspace/Optimizing-AI-Conv-on-Kunpeng920
mkdir -p kunpeng_conv_opt/results/g3_openmp \
         kunpeng_conv_opt/results/g4_affinity \
         kunpeng_conv_opt/results/g5_simd \
         kunpeng_conv_opt/results/g6_harris \
         kunpeng_conv_opt/results/g7_perf
```

命名规则建议如下：

- G3：`openmp_t01.txt`、`openmp_t02.txt`、`openmp_t04.txt`、`openmp_t08.txt`、`openmp_t16.txt`、`openmp_t32.txt`
- G4：`taskset_0_31_t32_run01.txt`、`taskset_0_15_t16_run01.txt`、`taskset_0_7_t8_run01.txt`
- G5：`scalar_conv.txt`、`simd_conv.txt`、`simd_perf.txt`
- G6：`harris_compare.txt`、`harris_perf.txt`
- G7：所有 `perf stat` 原始输出都保留，论文/报告中再提取表格。

## 3. 实验前环境确认

### Step 1：确认 CPU、系统和权限

```bash
uname -a
cat /etc/os-release
lscpu
nproc
```

需要记录的内容：

- 架构应为 `aarch64`。
- vCPU 数应为 32。
- CPU 型号应能体现 Kunpeng/鲲鹏平台。

### Step 2：确认编译器、OpenMP、perf、taskset

```bash
gcc --version
perf --version
taskset --help | head
```

如果 `perf` 不可用，先安装系统工具包；openEuler 20.03 常见做法如下：

```bash
sudo yum install -y perf util-linux gcc gcc-c++ make
```

如果 `perf stat` 报权限不足，临时降低内核限制：

```bash
sudo sh -c 'echo 1 > /proc/sys/kernel/perf_event_paranoid'
```

## 4. 编译全部实验程序

### Step 3：编译 OpenMP 大图卷积

```bash
gcc -O3 -fopenmp -march=armv8-a -o kunpeng_conv_opt/openmp_conv kunpeng_conv_opt/src/openmp_conv.c
```

### Step 4：编译直接卷积、缓存阻塞、内存访问顺序对照

```bash
gcc -O3 -march=armv8-a -o kunpeng_conv_opt/direct_large_conv kunpeng_conv_opt/src/direct_large_conv.c
gcc -O3 -march=armv8-a -o kunpeng_conv_opt/blocking_conv kunpeng_conv_opt/src/blocking_conv.c
gcc -O3 -march=armv8-a -o kunpeng_conv_opt/memory_order_conv kunpeng_conv_opt/src/memory_order_conv.c
```

### Step 5：编译 NEON SIMD 与 Harris 程序

```bash
gcc -O3 -march=armv8-a+simd -o kunpeng_conv_opt/convolve kunpeng_conv_opt/src/convolve.c
gcc -O3 -march=armv8-a+simd -o kunpeng_conv_opt/nosimdconvolve kunpeng_conv_opt/src/nosimdconvolve.c
gcc -O3 -march=armv8-a+simd -o kunpeng_conv_opt/harris_compare kunpeng_conv_opt/src/harris_compare.c
```

## 5. G3：OpenMP 多核并行优化

### Step 6：设置实验规模

建议先沿用当前代码默认的 `4096 x 4096`，重复次数从 3 提高到 10，降低偶然波动：

```bash
export OMP_PROC_BIND=false
export OMP_PLACES=cores
```

### Step 7：分别测试 1、2、4、8、16、32 线程

当前程序一次会输出全部线程数结果；为了便于报告引用，先运行一次完整表：

```bash
./kunpeng_conv_opt/openmp_conv 4096 4096 10 | tee kunpeng_conv_opt/results/g3_openmp/openmp_all_threads.txt
```

如果需要每个线程单独被 `perf stat` 采集，可以使用环境变量控制 OpenMP 最大线程数，并配合程序内部表格解读：

```bash
for t in 1 2 4 8 16 32; do
  echo "===== OMP_NUM_THREADS=${t} =====" | tee kunpeng_conv_opt/results/g3_openmp/openmp_t$(printf '%02d' ${t}).txt
  OMP_NUM_THREADS=${t} ./kunpeng_conv_opt/openmp_conv 4096 4096 10 | tee -a kunpeng_conv_opt/results/g3_openmp/openmp_t$(printf '%02d' ${t}).txt
done
```

### Step 8：计算并行效率

报告中使用公式：

```text
Speedup(T) = Time(1 thread) / Time(T threads)
Efficiency(T) = Speedup(T) / T
```

分析重点：

- 1 到 2 线程通常加速明显。
- 线程数增大后，内存带宽、cache 竞争、调度开销会导致加速比不再线性增长。
- 当 16/32 线程收益变小甚至下降时，需要结合 G7 的 cache-misses 和 cpu-migrations 解释。

## 6. G4：线程亲和性 taskset 实验

### Step 9：无绑定基线

```bash
for i in 1 2 3 4 5; do
  perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
    ./kunpeng_conv_opt/openmp_conv 4096 4096 10 \
    > kunpeng_conv_opt/results/g4_affinity/nobind_t32_run$(printf '%02d' ${i}).txt 2>&1
done
```

### Step 10：绑定到全部 32 个核心

```bash
for i in 1 2 3 4 5; do
  perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
    taskset -c 0-31 ./kunpeng_conv_opt/openmp_conv 4096 4096 10 \
    > kunpeng_conv_opt/results/g4_affinity/taskset_0_31_t32_run$(printf '%02d' ${i}).txt 2>&1
done
```

### Step 11：绑定到部分核心，观察迁移和稳定性

```bash
for range in 0-7 0-15; do
  for i in 1 2 3 4 5; do
    perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
      taskset -c ${range} ./kunpeng_conv_opt/openmp_conv 4096 4096 10 \
      > kunpeng_conv_opt/results/g4_affinity/taskset_${range//-/_}_run$(printf '%02d' ${i}).txt 2>&1
  done
done
```

### Step 12：配合 OpenMP 自身绑定策略

```bash
export OMP_PROC_BIND=close
export OMP_PLACES=cores
taskset -c 0-31 ./kunpeng_conv_opt/openmp_conv 4096 4096 10 | tee kunpeng_conv_opt/results/g4_affinity/omp_bind_close_0_31.txt

export OMP_PROC_BIND=spread
export OMP_PLACES=cores
taskset -c 0-31 ./kunpeng_conv_opt/openmp_conv 4096 4096 10 | tee kunpeng_conv_opt/results/g4_affinity/omp_bind_spread_0_31.txt
```

报告分析建议：

- `cpu-migrations` 降低：说明线程更稳定地停留在固定核心上。
- `cache-misses` 降低：说明缓存局部性改善。
- 运行时间标准差降低：说明绑定策略提高稳定性。
- 如果绑定到较少核心导致时间变长，是因为并行度被主动限制，不代表亲和性无效。

## 7. G5：ARM NEON SIMD 向量化优化

### Step 13：运行 scalar 与 SIMD 小卷积对照

```bash
./kunpeng_conv_opt/nosimdconvolve | tee kunpeng_conv_opt/results/g5_simd/scalar_conv.txt
./kunpeng_conv_opt/convolve | tee kunpeng_conv_opt/results/g5_simd/simd_conv.txt
```

### Step 14：用 perf 对 scalar/SIMD 采集指标

```bash
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./kunpeng_conv_opt/nosimdconvolve \
  > kunpeng_conv_opt/results/g5_simd/scalar_perf.txt 2>&1

perf stat -e cycles,instructions,cache-references,cache-misses \
  ./kunpeng_conv_opt/convolve \
  > kunpeng_conv_opt/results/g5_simd/simd_perf.txt 2>&1
```

### Step 15：报告中需要解释的 SIMD 关键点

- `ld1 {v0.4s}`：一次加载 4 个单精度浮点数。
- `fmul v0.4s, v0.4s, v3.4s`：4 路浮点乘法并行执行。
- `faddp`：向量内部做 pairwise reduction，把 4 路乘积累加成标量。
- 3x3 卷积被 padding 成 3x4，是为了让每行正好适配 128-bit NEON 寄存器的 4 个 float lane。

## 8. G6：Harris 角点检测应用

### Step 16：运行 Harris scalar/SIMD 对比

```bash
./kunpeng_conv_opt/harris_compare | tee kunpeng_conv_opt/results/g6_harris/harris_compare.txt
```

### Step 17：采集 Harris perf 指标

```bash
perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
  ./kunpeng_conv_opt/harris_compare \
  > kunpeng_conv_opt/results/g6_harris/harris_perf.txt 2>&1
```

### Step 18：报告中按流程说明 Harris

1. Sobel X/Y 计算水平与垂直梯度 `Ix`、`Iy`。
2. 构造结构张量分量：`Ix2 = Ix * Ix`、`Iy2 = Iy * Iy`、`Ixy = Ix * Iy`。
3. 使用 3x3 Gaussian 对 `Ix2`、`Iy2`、`Ixy` 平滑。
4. 计算 Harris 响应：`R = det(M) - k * trace(M)^2`。
5. 阈值筛选并做 3x3 非极大值抑制，输出角点矩阵。

## 9. G7：统一 perf 性能计数器分析

### Step 19：对主要程序统一采集 perf stat

```bash
perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
  ./kunpeng_conv_opt/direct_large_conv 4096 4096 10 \
  > kunpeng_conv_opt/results/g7_perf/direct_large_perf.txt 2>&1

perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
  ./kunpeng_conv_opt/openmp_conv 4096 4096 10 \
  > kunpeng_conv_opt/results/g7_perf/openmp_perf.txt 2>&1

perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
  ./kunpeng_conv_opt/memory_order_conv 4096 4096 10 \
  > kunpeng_conv_opt/results/g7_perf/memory_order_perf.txt 2>&1

perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations \
  ./kunpeng_conv_opt/harris_compare \
  > kunpeng_conv_opt/results/g7_perf/harris_perf.txt 2>&1
```

### Step 20：提取 perf 结果摘要

```bash
for f in kunpeng_conv_opt/results/g7_perf/*.txt; do
  echo "===== ${f} ====="
  egrep 'cycles|instructions|cache-references|cache-misses|cpu-migrations|seconds time elapsed' "${f}"
done | tee kunpeng_conv_opt/results/g7_perf/perf_summary.txt
```

报告中建议至少形成两张表：

1. `程序 / 时间 / cycles / instructions / IPC / cache-miss rate`。
2. `绑定策略 / 平均时间 / 标准差 / cpu-migrations / cache-misses`。

## 10. 推荐完成顺序

| 顺序 | 内容 | 预计产出 |
| --- | --- | --- |
| 1 | 在 32 vCPU Kunpeng 环境重新跑 G3 | OpenMP 线程数-加速比表、效率曲线。 |
| 2 | 跑 G7 的 perf 基线 | direct/openmp/SIMD/Harris 的性能计数器。 |
| 3 | 跑 G4 的 taskset 重复实验 | 无绑定和绑定策略的稳定性对比。 |
| 4 | 跑 G5 SIMD 对比 | scalar vs SIMD 输出、时间、perf 指标。 |
| 5 | 跑 G6 Harris 应用 | Harris 流程说明、角点输出、性能指标。 |
| 6 | 整理报告图表 | speedup 曲线、efficiency 曲线、cache miss 对比图、迁移次数对比图。 |

## 11. 最终报告写作提纲

1. 实验环境：kc1.8xlarge.2、32 vCPU、64 GiB、openEuler 20.03、ARM/Kunpeng。
2. 基础 3x3 卷积实现与计时方法。
3. OpenMP 并行策略、线程数测试、加速比与效率分析。
4. taskset/OpenMP 亲和性策略、迁移次数和 cache miss 分析。
5. NEON SIMD 汇编实现，解释 `ld1/fmul/faddp` 数据通路。
6. Sobel + Harris 角点检测应用流程与输出。
7. perf stat 硬件计数器总表。
8. 结论：多核并行受内存带宽和调度开销限制，SIMD 提升单核数据并行能力，亲和性可提升运行稳定性。
