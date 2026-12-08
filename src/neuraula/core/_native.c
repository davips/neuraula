/*
 * NeurAula native C99 execution kernels for MLP, Kohonen SOM, and Hopfield networks.
 * Compiled with -O3 for low-latency, zero-Python-overhead training and recall.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* Activation codes: 0=linear, 1=sigmoid, 2=tanh, 3=relu */
static inline double act_fn(double z, int code) {
    if (code == 1) {
        if (z > 40.0) z = 40.0;
        else if (z < -40.0) z = -40.0;
        return 1.0 / (1.0 + exp(-z));
    } else if (code == 2) {
        return tanh(z);
    } else if (code == 3) {
        return z > 0.0 ? z : 0.0;
    }
    return z;
}

static inline double act_deriv(double z, double a, int code) {
    if (code == 1) return a * (1.0 - a);
    if (code == 2) return 1.0 - a * a;
    if (code == 3) return z > 0.0 ? 1.0 : 0.0;
    return 1.0;
}

/*
 * Run `epochs` full-batch backpropagation updates for an arbitrary-depth MLP.
 * All layer weights, biases, and velocity buffers are packed contiguously.
 */
void mlp_train_epochs(
    int n_samples,
    int n_layers,
    const int *layer_sizes,
    const int *act_codes,
    const double *X,
    const double *y,
    double *weights,
    double *biases,
    double *vel_w,
    double *vel_b,
    double learning_rate,
    double momentum,
    int epochs,
    double *loss_out,
    double *acc_out
) {
    int n_trans = n_layers - 1;
    int max_width = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (layer_sizes[l] > max_width) max_width = layer_sizes[l];
    }

    int *w_off = (int *)malloc((size_t)n_trans * sizeof(int));
    int *b_off = (int *)malloc((size_t)n_trans * sizeof(int));
    int *a_off = (int *)malloc((size_t)n_layers * sizeof(int));
    int total_w = 0, total_b = 0, total_a = 0;
    for (int l = 0; l < n_layers; ++l) {
        a_off[l] = total_a;
        total_a += n_samples * layer_sizes[l];
    }
    for (int l = 0; l < n_trans; ++l) {
        w_off[l] = total_w;
        b_off[l] = total_b;
        total_w += layer_sizes[l] * layer_sizes[l + 1];
        total_b += layer_sizes[l + 1];
    }

    double *acts = (double *)malloc((size_t)total_a * sizeof(double));
    double *zs = (double *)malloc((size_t)total_a * sizeof(double));
    double *delta = (double *)malloc((size_t)(n_samples * max_width) * sizeof(double));
    double *delta_prev = (double *)malloc((size_t)(n_samples * max_width) * sizeof(double));
    double *grad_w = (double *)malloc((size_t)total_w * sizeof(double));
    double *grad_b = (double *)malloc((size_t)total_b * sizeof(double));

    /* Copy input X into acts[0] */
    memcpy(acts, X, (size_t)(n_samples * layer_sizes[0]) * sizeof(double));
    int out_dim = layer_sizes[n_layers - 1];
    double inv_n = 2.0 / (double)n_samples;

    for (int ep = 0; ep < epochs; ++ep) {
        /* Forward pass */
        for (int l = 0; l < n_trans; ++l) {
            int in_d = layer_sizes[l];
            int out_d = layer_sizes[l + 1];
            const double *A_in = acts + a_off[l];
            double *Z_out = zs + a_off[l + 1];
            double *A_out = acts + a_off[l + 1];
            const double *W = weights + w_off[l];
            const double *B = biases + b_off[l];
            int code = act_codes[l];

            for (int s = 0; s < n_samples; ++s) {
                const double *a_row = A_in + s * in_d;
                double *z_row = Z_out + s * out_d;
                double *o_row = A_out + s * out_d;
                for (int j = 0; j < out_d; ++j) {
                    double acc = B[j];
                    for (int i = 0; i < in_d; ++i) {
                        acc += a_row[i] * W[i * out_d + j];
                    }
                    z_row[j] = acc;
                    o_row[j] = act_fn(acc, code);
                }
            }
        }

        /* Compute MSE loss, accuracy, and output delta */
        const double *A_last = acts + a_off[n_layers - 1];
        const double *Z_last = zs + a_off[n_layers - 1];
        int last_code = act_codes[n_trans - 1];
        double mse = 0.0;
        int correct = 0;

        for (int s = 0; s < n_samples; ++s) {
            for (int j = 0; j < out_dim; ++j) {
                int idx = s * out_dim + j;
                double err = A_last[idx] - y[idx];
                mse += err * err;
                delta[idx] = inv_n * err * act_deriv(Z_last[idx], A_last[idx], last_code);
            }
            if (out_dim == 1) {
                int pred = A_last[s] >= 0.5 ? 1 : 0;
                int targ = y[s] >= 0.5 ? 1 : 0;
                if (pred == targ) correct++;
            } else {
                int p_best = 0, t_best = 0;
                for (int j = 1; j < out_dim; ++j) {
                    if (A_last[s * out_dim + j] > A_last[s * out_dim + p_best]) p_best = j;
                    if (y[s * out_dim + j] > y[s * out_dim + t_best]) t_best = j;
                }
                if (p_best == t_best) correct++;
            }
        }
        loss_out[ep] = mse / (double)(n_samples * out_dim);
        *acc_out = (double)correct / (double)n_samples;

        /* Backpropagation */
        for (int l = n_trans - 1; l >= 0; --l) {
            int in_d = layer_sizes[l];
            int out_d = layer_sizes[l + 1];
            const double *A_in = acts + a_off[l];
            double *gW = grad_w + w_off[l];
            double *gB = grad_b + b_off[l];

            memset(gW, 0, (size_t)(in_d * out_d) * sizeof(double));
            memset(gB, 0, (size_t)out_d * sizeof(double));

            for (int s = 0; s < n_samples; ++s) {
                const double *a_row = A_in + s * in_d;
                const double *d_row = delta + s * out_d;
                for (int j = 0; j < out_d; ++j) {
                    double dj = d_row[j];
                    gB[j] += dj;
                    for (int i = 0; i < in_d; ++i) {
                        gW[i * out_d + j] += a_row[i] * dj;
                    }
                }
            }

            if (l > 0) {
                const double *W = weights + w_off[l];
                const double *Z_in = zs + a_off[l];
                int prev_code = act_codes[l - 1];
                for (int s = 0; s < n_samples; ++s) {
                    const double *d_row = delta + s * out_d;
                    const double *z_row = Z_in + s * in_d;
                    const double *a_row = A_in + s * in_d;
                    double *dp_row = delta_prev + s * in_d;
                    for (int i = 0; i < in_d; ++i) {
                        double sum = 0.0;
                        for (int j = 0; j < out_d; ++j) {
                            sum += d_row[j] * W[i * out_d + j];
                        }
                        dp_row[i] = sum * act_deriv(z_row[i], a_row[i], prev_code);
                    }
                }
                double *tmp = delta;
                delta = delta_prev;
                delta_prev = tmp;
            }
        }

        /* Momentum SGD update */
        for (int i = 0; i < total_w; ++i) {
            vel_w[i] = momentum * vel_w[i] - learning_rate * grad_w[i];
            weights[i] += vel_w[i];
        }
        for (int i = 0; i < total_b; ++i) {
            vel_b[i] = momentum * vel_b[i] - learning_rate * grad_b[i];
            biases[i] += vel_b[i];
        }
    }

    free(w_off);
    free(b_off);
    free(a_off);
    free(acts);
    free(zs);
    free(delta);
    free(delta_prev);
    free(grad_w);
    free(grad_b);
}

/*
 * Run `epochs` of Kohonen SOM training in native C99.
 * neighborhood: 0=gaussian, 1=bubble
 */
void som_train_epochs(
    int rows,
    int cols,
    int input_dim,
    int n_samples,
    const double *X,
    const int *perm_orders, /* shape: epochs * n_samples */
    double *weights,        /* shape: rows * cols * input_dim */
    double initial_lr,
    double initial_sigma,
    int neighborhood,
    int start_epoch,
    int total_epochs,
    int epochs,
    double *qe_out,
    int *last_bmu_out,      /* [row, col] */
    double *final_lr_out,
    double *final_sigma_out
) {
    int n_nodes = rows * cols;
    double lr = initial_lr;
    double sigma = initial_sigma;
    int last_r = 0, last_c = 0;

    for (int ep = 0; ep < epochs; ++ep) {
        double p = (double)(start_epoch + ep) / (double)(total_epochs > 1 ? total_epochs : 1);
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        lr = initial_lr * exp(-2.5 * p);
        if (lr < 0.01) lr = 0.01;
        sigma = initial_sigma * exp(-2.5 * p);
        if (sigma < 0.5) sigma = 0.5;
        double inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
        double sig2 = sigma * sigma;

        const int *order = perm_orders + ep * n_samples;
        for (int s = 0; s < n_samples; ++s) {
            const double *x = X + order[s] * input_dim;

            /* Find BMU */
            int best_idx = 0;
            double best_dist = 1e300;
            for (int n = 0; n < n_nodes; ++n) {
                const double *w = weights + n * input_dim;
                double d2 = 0.0;
                for (int d = 0; d < input_dim; ++d) {
                    double diff = w[d] - x[d];
                    d2 += diff * diff;
                }
                if (d2 < best_dist) {
                    best_dist = d2;
                    best_idx = n;
                }
            }
            last_r = best_idx / cols;
            last_c = best_idx % cols;

            /* Update neighborhood prototypes */
            for (int r = 0; r < rows; ++r) {
                double dr = (double)(r - last_r);
                double dr2 = dr * dr;
                for (int c = 0; c < cols; ++c) {
                    double dc = (double)(c - last_c);
                    double gdist2 = dr2 + dc * dc;
                    double h;
                    if (neighborhood == 0) {
                        h = exp(-gdist2 * inv_2sig2);
                    } else {
                        h = gdist2 <= sig2 ? 1.0 : 0.0;
                    }
                    double step = lr * h;
                    if (step > 1e-12) {
                        double *w = weights + (r * cols + c) * input_dim;
                        for (int d = 0; d < input_dim; ++d) {
                            w[d] += step * (x[d] - w[d]);
                        }
                    }
                }
            }
        }

        /* Compute quantization error */
        double qe_sum = 0.0;
        for (int s = 0; s < n_samples; ++s) {
            const double *x = X + s * input_dim;
            double best_d2 = 1e300;
            for (int n = 0; n < n_nodes; ++n) {
                const double *w = weights + n * input_dim;
                double d2 = 0.0;
                for (int d = 0; d < input_dim; ++d) {
                    double diff = w[d] - x[d];
                    d2 += diff * diff;
                }
                if (d2 < best_d2) best_d2 = d2;
            }
            qe_sum += sqrt(best_d2);
        }
        qe_out[ep] = qe_sum / (double)n_samples;
    }

    last_bmu_out[0] = last_r;
    last_bmu_out[1] = last_c;
    *final_lr_out = lr;
    *final_sigma_out = sigma;
}

/*
 * Run up to `max_steps` asynchronous Hopfield updates in native C99.
 * Returns number of steps executed and populates energy_out[0..steps-1].
 */
int hopfield_recall_async(
    int n_neurons,
    const double *weights,
    signed char *state,
    const int *update_order, /* shape: max_steps */
    int max_steps,
    double *energy_out,
    int *last_idx_out,
    int *converged_out
) {
    int steps_done = 0;
    int last_idx = -1;
    int converged = 0;

    for (int st = 0; st < max_steps; ++st) {
        /* Prefer flipping a misaligned neuron if any exist */
        int chosen = -1;
        int start = update_order[st] % n_neurons;
        if (start < 0) start += n_neurons;

        for (int k = 0; k < n_neurons; ++k) {
            int idx = (start + k) % n_neurons;
            const double *row = weights + idx * n_neurons;
            double field = 0.0;
            for (int j = 0; j < n_neurons; ++j) {
                field += row[j] * (double)state[j];
            }
            signed char desired = (field > 0.0) ? 1 : ((field < 0.0) ? -1 : state[idx]);
            if (desired != state[idx]) {
                chosen = idx;
                state[idx] = desired;
                break;
            }
        }

        if (chosen == -1) {
            converged = 1;
            break;
        }

        last_idx = chosen;
        /* Compute energy E = -0.5 * s^T W s */
        double e = 0.0;
        for (int i = 0; i < n_neurons; ++i) {
            const double *row = weights + i * n_neurons;
            double acc = 0.0;
            for (int j = 0; j < n_neurons; ++j) {
                acc += row[j] * (double)state[j];
            }
            e += (double)state[i] * acc;
        }
        energy_out[steps_done] = -0.5 * e;
        steps_done++;
    }

    /* Final fixed-point check */
    if (!converged) {
        converged = 1;
        for (int i = 0; i < n_neurons; ++i) {
            const double *row = weights + i * n_neurons;
            double field = 0.0;
            for (int j = 0; j < n_neurons; ++j) {
                field += row[j] * (double)state[j];
            }
            signed char desired = (field > 0.0) ? 1 : ((field < 0.0) ? -1 : state[i]);
            if (desired != state[i]) {
                converged = 0;
                break;
            }
        }
    }

    *last_idx_out = last_idx;
    *converged_out = converged;
    return steps_done;
}
