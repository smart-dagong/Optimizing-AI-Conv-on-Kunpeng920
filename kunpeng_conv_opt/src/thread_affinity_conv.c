#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

#define DEFAULT_H 12288 
#define DEFAULT_W 12288
#define DEFAULT_REPEAT 3
#define DEFAULT_TRIALS 10

typedef struct
{
    double min_time;
    double max_time;
    double mean_time;
    double stddev_time;
} run_stats_t;

double now_sec(void)
{
    return omp_get_wtime();
}

void fill_input(float *input, int h, int w)
{
    for (int i = 0; i < h * w; i++)
    {
        input[i] = (float)((i * 13 + 7) % 256) / 255.0f;
    }
}

double checksum(float *output, int size)
{
    double sum = 0.0;

    for (int i = 0; i < size; i += 97)
    {
        sum += output[i];
    }

    return sum;
}

void conv3x3_openmp(float *input, float *kernel, float *output, int h, int w)
{
    int out_w = w - 2;

#pragma omp parallel for schedule(static)
    for (int y = 1; y < h - 1; y++)
    {
        for (int x = 1; x < w - 1; x++)
        {
            float sum = 0.0f;

            sum += input[(y - 1) * w + (x - 1)] * kernel[0];
            sum += input[(y - 1) * w + (x + 0)] * kernel[1];
            sum += input[(y - 1) * w + (x + 1)] * kernel[2];

            sum += input[(y + 0) * w + (x - 1)] * kernel[3];
            sum += input[(y + 0) * w + (x + 0)] * kernel[4];
            sum += input[(y + 0) * w + (x + 1)] * kernel[5];

            sum += input[(y + 1) * w + (x - 1)] * kernel[6];
            sum += input[(y + 1) * w + (x + 0)] * kernel[7];
            sum += input[(y + 1) * w + (x + 1)] * kernel[8];

            output[(y - 1) * out_w + (x - 1)] = sum;
        }
    }
}

void conv3x3_direct(float *input, float *kernel, float *output, int h, int w)
{
    int out_w = w - 2;

    for (int y = 1; y < h - 1; y++)
    {
        for (int x = 1; x < w - 1; x++)
        {
            float sum = 0.0f;

            sum += input[(y - 1) * w + (x - 1)] * kernel[0];
            sum += input[(y - 1) * w + (x + 0)] * kernel[1];
            sum += input[(y - 1) * w + (x + 1)] * kernel[2];

            sum += input[(y + 0) * w + (x - 1)] * kernel[3];
            sum += input[(y + 0) * w + (x + 0)] * kernel[4];
            sum += input[(y + 0) * w + (x + 1)] * kernel[5];

            sum += input[(y + 1) * w + (x - 1)] * kernel[6];
            sum += input[(y + 1) * w + (x + 0)] * kernel[7];
            sum += input[(y + 1) * w + (x + 1)] * kernel[8];

            output[(y - 1) * out_w + (x - 1)] = sum;
        }
    }
}

double run_openmp(float *input, float *kernel, float *output, int h, int w, int repeat)
{
    int out_h = h - 2;
    int out_w = w - 2;

    memset(output, 0, (size_t)out_h * out_w * sizeof(float));

    conv3x3_openmp(input, kernel, output, h, w);

    double start = now_sec();

    for (int r = 0; r < repeat; r++)
    {
        conv3x3_openmp(input, kernel, output, h, w);
    }

    double end = now_sec();

    return (end - start) / repeat;
}

double run_direct(float *input, float *kernel, float *output, int h, int w, int repeat)
{
    int out_h = h - 2;
    int out_w = w - 2;

    memset(output, 0, (size_t)out_h * out_w * sizeof(float));

    conv3x3_direct(input, kernel, output, h, w);

    double start = now_sec();

    for (int r = 0; r < repeat; r++)
    {
        conv3x3_direct(input, kernel, output, h, w);
    }

    double end = now_sec();

    return (end - start) / repeat;
}

run_stats_t summarize_trials(const double *times, int trials)
{
    run_stats_t stats;
    double sum = 0.0;
    double sum_sq = 0.0;

    stats.min_time = times[0];
    stats.max_time = times[0];

    for (int i = 0; i < trials; i++)
    {
        double value = times[i];

        if (value < stats.min_time)
        {
            stats.min_time = value;
        }

        if (value > stats.max_time)
        {
            stats.max_time = value;
        }

        sum += value;
        sum_sq += value * value;
    }

    stats.mean_time = sum / trials;

    double variance = sum_sq / trials - stats.mean_time * stats.mean_time;

    if (variance < 0.0)
    {
        variance = 0.0;
    }

    stats.stddev_time = sqrt(variance);

    return stats;
}

void print_affinity_mask(void)
{
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);

    if (sched_getaffinity(0, sizeof(mask), &mask) != 0)
    {
        perror("sched_getaffinity");
        return;
    }

    printf("Current CPU affinity: ");

    int printed = 0;
    int count = 0;

    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
    {
        if (CPU_ISSET(cpu, &mask))
        {
            if (printed > 0)
            {
                printf(", ");
            }

            printf("%d", cpu);
            printed++;
            count++;
        }
    }

    printf("\n");
    printf("Allowed CPUs: %d\n", count);
#else
    printf("Current CPU affinity: unavailable on this platform\n");
#endif
}

#ifdef __linux__
void print_allowed_cpu_list(void)
{
    FILE *status = fopen("/proc/self/status", "r");

    if (status == NULL)
    {
        perror("fopen(/proc/self/status)");
        return;
    }

    char line[512];

    while (fgets(line, sizeof(line), status) != NULL)
    {
        if (strncmp(line, "Cpus_allowed_list:", 18) == 0)
        {
            printf("%s", line);
            break;
        }
    }

    fclose(status);
}
#endif

int main(int argc, char **argv)
{
    int h = DEFAULT_H;
    int w = DEFAULT_W;
    int repeat = DEFAULT_REPEAT;
    int trials = DEFAULT_TRIALS;

    if (argc >= 2)
    {
        h = atoi(argv[1]);
    }

    if (argc >= 3)
    {
        w = atoi(argv[2]);
    }

    if (argc >= 4)
    {
        repeat = atoi(argv[3]);
    }

    if (argc >= 5)
    {
        trials = atoi(argv[4]);
    }

    if (h < 3 || w < 3 || repeat <= 0 || trials <= 0)
    {
        printf("Invalid arguments.\n");
        printf("Usage: %s [height] [width] [repeat] [trials]\n", argv[0]);
        return 1;
    }

    int out_h = h - 2;
    int out_w = w - 2;

    size_t input_bytes = (size_t)h * w * sizeof(float);
    size_t output_bytes = (size_t)out_h * out_w * sizeof(float);

    float *input = NULL;
    float *output = NULL;

    if (posix_memalign((void **)&input, 64, input_bytes) != 0 ||
        posix_memalign((void **)&output, 64, output_bytes) != 0)
    {
        printf("Memory allocation failed.\n");
        free(input);
        free(output);
        return 1;
    }

    float kernel[9] =
    {
         0.0f, -1.0f,  0.0f,
        -1.0f,  5.0f, -1.0f,
         0.0f, -1.0f,  0.0f
    };

    fill_input(input, h, w);
    omp_set_dynamic(0);

    printf("Thread affinity convolution benchmark\n");
    printf("Input size:  %d x %d\n", h, w);
    printf("Output size: %d x %d\n", out_h, out_w);
    printf("Repeat:      %d\n", repeat);
    printf("Trials:      %d\n", trials);
    printf("OpenMP max threads: %d\n", omp_get_max_threads());
    printf("OpenMP available CPUs: %d\n", omp_get_num_procs());
    print_affinity_mask();
#ifdef __linux__
    print_allowed_cpu_list();
#endif
    printf("\n");

    double direct_time = run_direct(input, kernel, output, h, w, repeat);
    double direct_cs = checksum(output, out_h * out_w);

    printf("Direct baseline time: %.6f s\n", direct_time);
    printf("Direct checksum:      %.6f\n", direct_cs);
    printf("\n");

    double *trial_times = (double *)malloc((size_t)trials * sizeof(double));

    if (trial_times == NULL)
    {
        printf("Trial buffer allocation failed.\n");
        free(input);
        free(output);
        return 1;
    }

    printf("%-8s %-15s %-15s\n", "Trial", "Time(s)", "Checksum");
    printf("---------------------------------------------\n");

    for (int i = 0; i < trials; i++)
    {
        trial_times[i] = run_openmp(input, kernel, output, h, w, repeat);
        double cs = checksum(output, out_h * out_w);

        printf("%-8d %-15.6f %-15.6f\n", i + 1, trial_times[i], cs);
    }

    run_stats_t stats = summarize_trials(trial_times, trials);
    double cv = 0.0;

    if (stats.mean_time > 0.0)
    {
        cv = stats.stddev_time / stats.mean_time * 100.0;
    }

    printf("\n");
    printf("OpenMP mean time:    %.6f s\n", stats.mean_time);
    printf("OpenMP min / max:    %.6f s / %.6f s\n", stats.min_time, stats.max_time);
    printf("OpenMP stddev:       %.6f s\n", stats.stddev_time);
    printf("OpenMP CV:           %.2f%%\n", cv);
    printf("Speedup vs baseline: %.3fx\n", direct_time / stats.mean_time);
    printf("\n");
    printf("Recommended commands:\n");
    printf("  OMP_NUM_THREADS=8 ./thread_affinity_conv %d %d %d %d\n", h, w, repeat, trials);
    printf("  OMP_NUM_THREADS=8 taskset -c 0-7 ./thread_affinity_conv %d %d %d %d\n", h, w, repeat, trials);
    printf("  OMP_NUM_THREADS=8 perf stat -e cycles,instructions,cache-references,cache-misses,cpu-migrations taskset -c 0-7 ./thread_affinity_conv %d %d %d %d\n",
           h, w, repeat, trials);

    free(trial_times);
    free(input);
    free(output);

    return 0;
}
