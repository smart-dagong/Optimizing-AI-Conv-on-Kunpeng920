#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEFAULT_H 4096
#define DEFAULT_W 4096
#define DEFAULT_REPEAT 3

double now_sec()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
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

void conv3x3_blocking(float *input, float *kernel, float *output, int h, int w, int tile)
{
    int out_w = w - 2;

    for (int by = 1; by < h - 1; by += tile)
    {
        int y_end = by + tile;
        if (y_end > h - 1)
        {
            y_end = h - 1;
        }

        for (int bx = 1; bx < w - 1; bx += tile)
        {
            int x_end = bx + tile;
            if (x_end > w - 1)
            {
                x_end = w - 1;
            }

            for (int y = by; y < y_end; y++)
            {
                for (int x = bx; x < x_end; x++)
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
    }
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

double run_blocking(float *input, float *kernel, float *output, int h, int w, int tile, int repeat)
{
    int out_h = h - 2;
    int out_w = w - 2;

    memset(output, 0, (size_t)out_h * out_w * sizeof(float));
    conv3x3_blocking(input, kernel, output, h, w, tile);

    double start = now_sec();

    for (int r = 0; r < repeat; r++)
    {
        conv3x3_blocking(input, kernel, output, h, w, tile);
    }

    double end = now_sec();

    return (end - start) / repeat;
}

int main(int argc, char **argv)
{
    int h = DEFAULT_H;
    int w = DEFAULT_W;
    int repeat = DEFAULT_REPEAT;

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

    int out_h = h - 2;
    int out_w = w - 2;

    size_t input_bytes = (size_t)h * w * sizeof(float);
    size_t output_bytes = (size_t)out_h * out_w * sizeof(float);

    float *input = NULL;
    float *output = NULL;

    posix_memalign((void **)&input, 64, input_bytes);
    posix_memalign((void **)&output, 64, output_bytes);

    if (input == NULL || output == NULL)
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

    int tiles[4] = {32, 64, 128, 256};

    fill_input(input, h, w);

    printf("Cache Blocking convolution benchmark\n");
    printf("Input size:  %d x %d\n", h, w);
    printf("Output size: %d x %d\n", out_h, out_w);
    printf("Repeat:      %d\n", repeat);
    printf("\n");

    double direct_time = run_direct(input, kernel, output, h, w, repeat);
    double direct_checksum = checksum(output, out_h * out_w);

    printf("Direct convolution time: %.6f s\n", direct_time);
    printf("Direct checksum:         %.6f\n", direct_checksum);
    printf("\n");

    printf("%-12s %-15s %-15s %-15s\n", "Tile", "Time(s)", "Speedup", "Checksum");
    printf("------------------------------------------------------------\n");

    for (int i = 0; i < 4; i++)
    {
        int tile = tiles[i];

        double block_time = run_blocking(input, kernel, output, h, w, tile, repeat);
        double block_checksum = checksum(output, out_h * out_w);

        printf("%-12d %-15.6f %-15.3f %-15.6f\n",
               tile,
               block_time,
               direct_time / block_time,
               block_checksum);
    }

    free(input);
    free(output);

    return 0;
}
