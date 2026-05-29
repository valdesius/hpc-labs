#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NAME 64

typedef struct {
    char name[MAX_NAME];
    double *values;
} Organization;

typedef struct {
    int active;
    char *label;
} Cluster;

static char *duplicate_string(const char *text) {
    size_t length = strlen(text) + 1;
    char *copy = (char *)malloc(length);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, text, length);
    return copy;
}

static void free_organizations(Organization *organizations, int count) {
    if (!organizations) {
        return;
    }

    for (int i = 0; i < count; i++) {
        free(organizations[i].values);
    }
    free(organizations);
}

static int read_input(const char *filename, Organization **organizations,
                      int *count, int *feature_count) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Cannot open %s: %s\n", filename, strerror(errno));
        return 0;
    }

    if (fscanf(file, "%d %d", count, feature_count) != 2 ||
        *count < 2 || *feature_count < 1) {
        fprintf(stderr, "Invalid header in %s\n", filename);
        fclose(file);
        return 0;
    }

    *organizations = (Organization *)calloc((size_t)*count, sizeof(Organization));
    if (!*organizations) {
        fprintf(stderr, "Not enough memory for organizations\n");
        fclose(file);
        return 0;
    }

    for (int i = 0; i < *count; i++) {
        Organization *organization = &(*organizations)[i];
        organization->values = (double *)malloc((size_t)*feature_count * sizeof(double));
        if (!organization->values) {
            fprintf(stderr, "Not enough memory for features\n");
            free_organizations(*organizations, *count);
            fclose(file);
            return 0;
        }

        if (fscanf(file, "%63s", organization->name) != 1) {
            fprintf(stderr, "Missing organization name at row %d\n", i + 1);
            free_organizations(*organizations, *count);
            fclose(file);
            return 0;
        }

        for (int j = 0; j < *feature_count; j++) {
            if (fscanf(file, "%lf", &organization->values[j]) != 1) {
                fprintf(stderr, "Missing feature %d at row %d\n", j + 1, i + 1);
                free_organizations(*organizations, *count);
                fclose(file);
                return 0;
            }
        }
    }

    fclose(file);
    return 1;
}

static int normalize_features(Organization *organizations, int count, int feature_count) {
    double *means = (double *)calloc((size_t)feature_count, sizeof(double));
    double *stddevs = (double *)calloc((size_t)feature_count, sizeof(double));
    if (!means || !stddevs) {
        fprintf(stderr, "Not enough memory for normalization\n");
        free(means);
        free(stddevs);
        return 0;
    }

    for (int j = 0; j < feature_count; j++) {
        for (int i = 0; i < count; i++) {
            means[j] += organizations[i].values[j];
        }
        means[j] /= count;

        for (int i = 0; i < count; i++) {
            double diff = organizations[i].values[j] - means[j];
            stddevs[j] += diff * diff;
        }
        stddevs[j] = sqrt(stddevs[j] / count);
        if (stddevs[j] == 0.0) {
            stddevs[j] = 1.0;
        }
    }

    for (int i = 0; i < count; i++) {
        for (int j = 0; j < feature_count; j++) {
            organizations[i].values[j] =
                (organizations[i].values[j] - means[j]) / stddevs[j];
        }
    }

    free(means);
    free(stddevs);
    return 1;
}

static double distance_between(const Organization *a, const Organization *b,
                               int feature_count) {
    double sum = 0.0;
    for (int i = 0; i < feature_count; i++) {
        double diff = a->values[i] - b->values[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

static double *create_distance_matrix(const Organization *organizations, int count,
                                      int feature_count) {
    double *distances = (double *)calloc((size_t)count * (size_t)count, sizeof(double));
    if (!distances) {
        fprintf(stderr, "Not enough memory for distance matrix\n");
        return NULL;
    }

    for (int i = 0; i < count; i++) {
        for (int j = i + 1; j < count; j++) {
            double distance = distance_between(&organizations[i], &organizations[j],
                                               feature_count);
            distances[i * count + j] = distance;
            distances[j * count + i] = distance;
        }
    }

    return distances;
}

static void print_normalized_data(FILE *file, const Organization *organizations,
                                  int count, int feature_count) {
    fprintf(file, "Normalized data (z-score):\n");
    for (int i = 0; i < count; i++) {
        fprintf(file, "%s", organizations[i].name);
        for (int j = 0; j < feature_count; j++) {
            fprintf(file, " %.4f", organizations[i].values[j]);
        }
        fprintf(file, "\n");
    }
    fprintf(file, "\n");
}

static int run_wpgma(const Organization *organizations, int count,
                     const double *initial_distances, const char *filename) {
    FILE *file = fopen(filename, "a");
    if (!file) {
        fprintf(stderr, "Cannot open %s: %s\n", filename, strerror(errno));
        return 0;
    }

    Cluster *clusters = (Cluster *)calloc((size_t)count, sizeof(Cluster));
    double *distances = (double *)malloc((size_t)count * (size_t)count * sizeof(double));
    if (!clusters || !distances) {
        fprintf(stderr, "Not enough memory for WPGMA\n");
        free(clusters);
        free(distances);
        fclose(file);
        return 0;
    }

    memcpy(distances, initial_distances, (size_t)count * (size_t)count * sizeof(double));

    for (int i = 0; i < count; i++) {
        clusters[i].active = 1;
        clusters[i].label = duplicate_string(organizations[i].name);
        if (!clusters[i].label) {
            fprintf(stderr, "Not enough memory for cluster label\n");
            for (int k = 0; k < i; k++) {
                free(clusters[k].label);
            }
            free(clusters);
            free(distances);
            fclose(file);
            return 0;
        }
    }

    fprintf(file, "WPGMA merge steps:\n");

    int active_count = count;
    int step = 1;
    while (active_count > 1) {
        int first = -1;
        int second = -1;
        double best_distance = DBL_MAX;

        for (int i = 0; i < count; i++) {
            if (!clusters[i].active) {
                continue;
            }

            for (int j = i + 1; j < count; j++) {
                if (clusters[j].active && distances[i * count + j] < best_distance) {
                    best_distance = distances[i * count + j];
                    first = i;
                    second = j;
                }
            }
        }

        if (first < 0 || second < 0) {
            break;
        }

        fprintf(file, "%d. merge %s + %s, distance = %.6f\n",
                step, clusters[first].label, clusters[second].label, best_distance);

        size_t new_length = strlen(clusters[first].label) +
                            strlen(clusters[second].label) + 4;
        char *new_label = (char *)malloc(new_length);
        if (!new_label) {
            fprintf(stderr, "Not enough memory for merged cluster\n");
            break;
        }
        snprintf(new_label, new_length, "(%s,%s)", clusters[first].label,
                 clusters[second].label);

        for (int k = 0; k < count; k++) {
            if (!clusters[k].active || k == first || k == second) {
                continue;
            }

            double updated = (distances[first * count + k] +
                              distances[second * count + k]) / 2.0;
            distances[first * count + k] = updated;
            distances[k * count + first] = updated;
        }

        free(clusters[first].label);
        free(clusters[second].label);
        clusters[first].label = new_label;
        clusters[second].label = NULL;
        clusters[second].active = 0;
        active_count--;
        step++;
    }

    for (int i = 0; i < count; i++) {
        if (clusters[i].active) {
            fprintf(file, "\nNewick tree:\n%s;\n", clusters[i].label);
            break;
        }
    }

    for (int i = 0; i < count; i++) {
        free(clusters[i].label);
    }
    free(clusters);
    free(distances);
    fclose(file);
    return active_count == 1;
}

int main(void) {
    Organization *organizations = NULL;
    int count = 0;
    int feature_count = 0;
    int ok = 0;

    if (!read_input("input.txt", &organizations, &count, &feature_count)) {
        return EXIT_FAILURE;
    }

    if (!normalize_features(organizations, count, feature_count)) {
        free_organizations(organizations, count);
        return EXIT_FAILURE;
    }

    double *distances = create_distance_matrix(organizations, count, feature_count);
    if (!distances) {
        free_organizations(organizations, count);
        return EXIT_FAILURE;
    }

    FILE *output = fopen("output.txt", "w");
    if (!output) {
        fprintf(stderr, "Cannot open output.txt: %s\n", strerror(errno));
        free(distances);
        free_organizations(organizations, count);
        return EXIT_FAILURE;
    }
    print_normalized_data(output, organizations, count, feature_count);
    fclose(output);

    ok = run_wpgma(organizations, count, distances, "output.txt");
    if (ok) {
        printf("WPGMA clustering written to output.txt (%d objects)\n", count);
    }

    free(distances);
    free_organizations(organizations, count);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
