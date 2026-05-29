#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

typedef struct {
    size_t rows;
    size_t cols;
    double *data;
} Matrix;

static void free_matrix(Matrix *matrix) {
    free(matrix->data);
    matrix->data = NULL;
    matrix->rows = 0;
    matrix->cols = 0;
}

static int checked_mul_size(size_t a, size_t b, size_t *result) {
    if (a != 0 && b > ((size_t)-1) / a) {
        return 0;
    }

    *result = a * b;
    return 1;
}

static int read_matrix(const char *filename, Matrix *matrix) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Cannot open %s: %s\n", filename, strerror(errno));
        return 0;
    }

    matrix->rows = 0;
    matrix->cols = 0;
    matrix->data = NULL;

    if (fscanf(file, "%zu %zu", &matrix->rows, &matrix->cols) != 2) {
        fprintf(stderr, "Invalid matrix size in %s\n", filename);
        fclose(file);
        return 0;
    }

    if (matrix->rows == 0 || matrix->cols == 0) {
        fprintf(stderr, "Matrix size in %s must be positive\n", filename);
        fclose(file);
        return 0;
    }

    size_t count = 0;
    if (!checked_mul_size(matrix->rows, matrix->cols, &count)) {
        fprintf(stderr, "Matrix in %s is too large\n", filename);
        fclose(file);
        return 0;
    }

    matrix->data = (double *)malloc(count * sizeof(double));
    if (!matrix->data) {
        fprintf(stderr, "Not enough memory for %s\n", filename);
        fclose(file);
        return 0;
    }

    for (size_t i = 0; i < count; i++) {
        if (fscanf(file, "%lf", &matrix->data[i]) != 1) {
            fprintf(stderr, "Not enough matrix values in %s\n", filename);
            free_matrix(matrix);
            fclose(file);
            return 0;
        }
    }

    fclose(file);
    return 1;
}

static int write_matrix(const char *filename, const Matrix *matrix) {
    FILE *file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Cannot open %s: %s\n", filename, strerror(errno));
        return 0;
    }

    fprintf(file, "%zu %zu\n", matrix->rows, matrix->cols);
    for (size_t i = 0; i < matrix->rows; i++) {
        for (size_t j = 0; j < matrix->cols; j++) {
            fprintf(file, "%.10g%c", matrix->data[i * matrix->cols + j],
                    j + 1 == matrix->cols ? '\n' : ' ');
        }
    }

    fclose(file);
    return 1;
}

static int create_matrix(size_t rows, size_t cols, Matrix *matrix) {
    size_t count = 0;
    if (!checked_mul_size(rows, cols, &count)) {
        fprintf(stderr, "Result matrix is too large\n");
        return 0;
    }

    matrix->rows = rows;
    matrix->cols = cols;
    matrix->data = (double *)calloc(count, sizeof(double));
    if (!matrix->data) {
        fprintf(stderr, "Not enough memory for result matrix\n");
        return 0;
    }

    return 1;
}

#if !defined(__CUDACC__) && !defined(_OPENACC)
static void multiply_cpu(const Matrix *a, const Matrix *b, Matrix *c) {
    for (size_t i = 0; i < a->rows; i++) {
        for (size_t j = 0; j < b->cols; j++) {
            double sum = 0.0;
            for (size_t k = 0; k < a->cols; k++) {
                sum += a->data[i * a->cols + k] * b->data[k * b->cols + j];
            }
            c->data[i * c->cols + j] = sum;
        }
    }
}
#endif

#ifdef _OPENACC
static void multiply_openacc(const Matrix *a, const Matrix *b, Matrix *c) {
    size_t a_rows = a->rows;
    size_t a_cols = a->cols;
    size_t b_cols = b->cols;
    double *a_data = a->data;
    double *b_data = b->data;
    double *c_data = c->data;

#pragma acc data copyin(a_data[0:a_rows * a_cols], b_data[0:a_cols * b_cols]) copyout(c_data[0:a_rows * b_cols])
    {
#pragma acc parallel loop collapse(2)
        for (size_t i = 0; i < a_rows; i++) {
            for (size_t j = 0; j < b_cols; j++) {
                double sum = 0.0;
#pragma acc loop reduction(+:sum)
                for (size_t k = 0; k < a_cols; k++) {
                    sum += a_data[i * a_cols + k] * b_data[k * b_cols + j];
                }
                c_data[i * b_cols + j] = sum;
            }
        }
    }
}
#endif

#ifdef __CUDACC__
__global__ static void multiply_kernel(const double *a, const double *b, double *c,
                                       size_t a_rows, size_t a_cols, size_t b_cols) {
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= a_rows || col >= b_cols) {
        return;
    }

    double sum = 0.0;
    for (size_t k = 0; k < a_cols; k++) {
        sum += a[row * a_cols + k] * b[k * b_cols + col];
    }
    c[row * b_cols + col] = sum;
}

static int cuda_ok(cudaError_t status, const char *message) {
    if (status == cudaSuccess) {
        return 1;
    }

    fprintf(stderr, "%s: %s\n", message, cudaGetErrorString(status));
    return 0;
}

static int multiply_cuda(const Matrix *a, const Matrix *b, Matrix *c) {
    double *dev_a = NULL;
    double *dev_b = NULL;
    double *dev_c = NULL;
    size_t a_count = a->rows * a->cols;
    size_t b_count = b->rows * b->cols;
    size_t c_count = c->rows * c->cols;
    size_t a_bytes = a_count * sizeof(double);
    size_t b_bytes = b_count * sizeof(double);
    size_t c_bytes = c_count * sizeof(double);

    if (!cuda_ok(cudaMalloc((void **)&dev_a, a_bytes), "cudaMalloc A") ||
        !cuda_ok(cudaMalloc((void **)&dev_b, b_bytes), "cudaMalloc B") ||
        !cuda_ok(cudaMalloc((void **)&dev_c, c_bytes), "cudaMalloc C") ||
        !cuda_ok(cudaMemcpy(dev_a, a->data, a_bytes, cudaMemcpyHostToDevice), "cudaMemcpy A") ||
        !cuda_ok(cudaMemcpy(dev_b, b->data, b_bytes, cudaMemcpyHostToDevice), "cudaMemcpy B")) {
        cudaFree(dev_a);
        cudaFree(dev_b);
        cudaFree(dev_c);
        return 0;
    }

    dim3 block(16, 16);
    dim3 grid((unsigned int)((b->cols + block.x - 1) / block.x),
              (unsigned int)((a->rows + block.y - 1) / block.y));
    multiply_kernel<<<grid, block>>>(dev_a, dev_b, dev_c, a->rows, a->cols, b->cols);

    if (!cuda_ok(cudaGetLastError(), "CUDA kernel launch") ||
        !cuda_ok(cudaDeviceSynchronize(), "CUDA kernel execution") ||
        !cuda_ok(cudaMemcpy(c->data, dev_c, c_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy C")) {
        cudaFree(dev_a);
        cudaFree(dev_b);
        cudaFree(dev_c);
        return 0;
    }

    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    return 1;
}
#endif

static int multiply_matrices(const Matrix *a, const Matrix *b, Matrix *c) {
    if (a->cols != b->rows) {
        fprintf(stderr, "Cannot multiply %zux%zu by %zux%zu\n",
                a->rows, a->cols, b->rows, b->cols);
        return 0;
    }

    if (!create_matrix(a->rows, b->cols, c)) {
        return 0;
    }

#ifdef __CUDACC__
    if (!multiply_cuda(a, b, c)) {
        free_matrix(c);
        return 0;
    }
#elif defined(_OPENACC)
    multiply_openacc(a, b, c);
#else
    multiply_cpu(a, b, c);
#endif

    return 1;
}

int main(void) {
    Matrix a = {0, 0, NULL};
    Matrix b = {0, 0, NULL};
    Matrix c = {0, 0, NULL};
    int ok = 0;

    if (!read_matrix("input1.txt", &a) || !read_matrix("input2.txt", &b)) {
        goto cleanup;
    }

    if (!multiply_matrices(&a, &b, &c)) {
        goto cleanup;
    }

    if (!write_matrix("output.txt", &c)) {
        goto cleanup;
    }

    printf("Result written to output.txt (%zux%zu)\n", c.rows, c.cols);
    ok = 1;

cleanup:
    free_matrix(&a);
    free_matrix(&b);
    free_matrix(&c);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
