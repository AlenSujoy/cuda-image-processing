#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define WIDTH 256
#define HEIGHT 256
#define NUM_IMAGES 100

__global__ void blurKernel(unsigned char* input, unsigned char* output,
                           int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int sum = 0;
    int count = 0;

    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                count++;
            }
        }
    }

    output[y * width + x] = sum / count;
}

void generateImage(unsigned char* img, int size)
{
    for (int i = 0; i < size; i++)
        img[i] = rand() % 256;
}

int main()
{
    int size = WIDTH * HEIGHT;
    size_t bytes = size * sizeof(unsigned char);

    printf("Processing %d images on GPU...\n", NUM_IMAGES);

    for (int img = 0; img < NUM_IMAGES; img++)
    {
        unsigned char *h_input = (unsigned char*)malloc(bytes);
        unsigned char *h_output = (unsigned char*)malloc(bytes);

        generateImage(h_input, size);

        unsigned char *d_input, *d_output;
        cudaMalloc(&d_input, bytes);
        cudaMalloc(&d_output, bytes);

        cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

        dim3 block(16,16);
        dim3 grid((WIDTH+15)/16, (HEIGHT+15)/16);

        blurKernel<<<grid, block>>>(d_input, d_output, WIDTH, HEIGHT);

        cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost);

        printf("Image %d processed\n", img);

        cudaFree(d_input);
        cudaFree(d_output);
        free(h_input);
        free(h_output);
    }

    printf("All images processed successfully!\n");
    return 0;
}
