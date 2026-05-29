#include <mpi.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>

#define CHUNK_SIZE (1 << 20)
#define PROGRESS_BATCH 64

// Битовая упаковка
void set_bit(char *sieve, uint64_t index) {
    sieve[index >> 3] |= (char)(1u << (index & 7));
}

int get_bit(char *sieve, uint64_t index) {
    return (sieve[index >> 3] >> (index & 7)) & 1;
}

// Сегментированное решето на одном блоке
uint64_t sieve_block(uint64_t low, uint64_t high, uint64_t *primes, int prime_count) {
    if (high < 2) return 0;

    uint64_t start = low < 3 ? 3 : (low | 1);  // первое нечётное >= low, но не 1
    uint64_t block_size = high >= start ? ((high - start) / 2 + 1) : 0;
    
    char *segment = (char*)calloc((block_size + 7) / 8, 1);
    if (!segment) return 0;

    uint64_t count = 0;
    
    // Число 2
    if (low <= 2 && 2 <= high) count++;
    
    for (int i = 1; i < prime_count; i++) {
        uint64_t p = primes[i];
        uint64_t first_multiple = (start + p - 1) / p * p;
        if (first_multiple < p * p) first_multiple = p * p;
        if (first_multiple % 2 == 0) first_multiple += p;
        
        for (uint64_t j = first_multiple; j <= high; j += p * 2) {
            uint64_t idx = (j - start) / 2;
            set_bit(segment, idx);
        }
    }

    // Подсчёт простых чисел
    for (uint64_t num = start; num <= high; num += 2) {
        uint64_t idx = (num - start) / 2;
        if (!get_bit(segment, idx)) count++;
    }

    free(segment);
    return count;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    uint64_t L1 = 1;
    uint64_t L2 = 1000000000000ULL;  // 10^12

    if (argc == 3) {
        L1 = strtoull(argv[1], NULL, 10);
        L2 = strtoull(argv[2], NULL, 10);
    }

    double start_time = MPI_Wtime();

    // Шаг 1: найти простые до sqrt(L2)
    uint64_t limit = (uint64_t)sqrt(L2) + 1;
    uint64_t *base_primes = (uint64_t*)malloc((limit + 1) * sizeof(uint64_t));
    int base_count = 0;

    char *sieve = (char*)calloc(limit + 1, 1);
    for (uint64_t i = 2; i <= limit; i++) {
        if (!sieve[i]) {
            base_primes[base_count++] = i;
            for (uint64_t j = i * i; j <= limit; j += i)
                sieve[j] = 1;
        }
    }
    free(sieve);

    // Шаг 2: разбить [L1, L2] между MPI-процессами
    uint64_t total_range = L2 - L1 + 1;
    uint64_t block_size = (total_range + size - 1) / size;
    uint64_t start = L1 + rank * block_size;
    uint64_t end = start + block_size - 1;
    if (end > L2) end = L2;

    // Шаг 3: считать простые в своей части
    uint64_t local_count = 0;
    uint64_t local_completed = 0;
    uint64_t local_segments = start <= end ? (end - start) / CHUNK_SIZE + 1 : 0;
    uint64_t max_segments = 0;

    MPI_Allreduce(&local_segments, &max_segments, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

    int last_percent = -1;
    for (uint64_t batch_start = 0; batch_start < max_segments; batch_start += PROGRESS_BATCH) {
        uint64_t batch_end = batch_start + PROGRESS_BATCH;
        if (batch_end > max_segments) batch_end = max_segments;

        for (uint64_t seg_index = batch_start; seg_index < batch_end; seg_index++) {
            if (seg_index >= local_segments) continue;

            uint64_t seg_start = start + seg_index * CHUNK_SIZE;
            uint64_t seg_end = seg_start + CHUNK_SIZE - 1;
            if (seg_end > end) seg_end = end;

            local_count += sieve_block(seg_start, seg_end, base_primes, base_count);
            local_completed += seg_end - seg_start + 1;
        }

        uint64_t global_completed = 0;
        MPI_Reduce(&local_completed, &global_completed, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0 && total_range > 0) {
            int percent = (int)((global_completed * 100) / total_range);
            if (percent != last_percent || global_completed == total_range) {
                double now = MPI_Wtime();
                double elapsed = now - start_time;
                double eta = global_completed > 0
                    ? elapsed * ((double)(total_range - global_completed) / (double)global_completed)
                    : 0.0;

                printf("\rProgress: %3d%% (%" PRIu64 "/%" PRIu64 ") elapsed: %.1fs ETA: %.1fs",
                       percent, global_completed, total_range, elapsed, eta);
                fflush(stdout);
                last_percent = percent;
            }
        }
    }

    // Шаг 4: собрать результат (используем MPI_SUM с 64-битным типом)
    uint64_t global_count = 0;
    MPI_Reduce(&local_count, &global_count, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    if (rank == 0) {
        printf("\n");
        printf("Total primes in [%" PRIu64 ", %" PRIu64 "] = %" PRIu64 "\n", L1, L2, global_count);
        printf("Time: %.2f seconds\n", end_time - start_time);
    }

    free(base_primes);
    MPI_Finalize();
    return 0;
}
