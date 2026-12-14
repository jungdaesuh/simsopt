#include "xsimd/xsimd.hpp"
#include "simdhelpers.h"
#include "vec3dsimd.h"
#include "xtensor/containers/xarray.hpp"
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if __cplusplus >= 201703L
#define MYIF(c) if constexpr(c)
#else
#define MYIF(c) if(c)
#endif

#if defined(USE_XSIMD)
template<class T, int deriv> void boozer_residual_impl(double G, double iota, T& B, T& dB_dx, T& d2B_dx2, T& xphi, T& xtheta, T& dx_ds, T& dxphi_ds, T& dxtheta_ds, double& res, T& dres, T& d2res, size_t ndofs, bool weight_inv_modB){
    int nphi = xphi.shape(0);
    int ntheta = xtheta.shape(1);
    int npts = nphi * ntheta;
    if (npts == 0) {
        return;
    }

    constexpr size_t simd_size = xsimd::simd_type<double>::size;
    const size_t dim = ndofs + 2;
    const bool use_direct_row_major_deriv1 =
        (deriv == 1)
        && (ndofs > 0)
        && (dx_ds.layout() == xt::layout_type::row_major)
        && (dxphi_ds.layout() == xt::layout_type::row_major)
        && (dxtheta_ds.layout() == xt::layout_type::row_major);

    constexpr int FIXED_BLOCKS = 16;
    const int nblocks = (npts >= 32) ? std::min(npts, FIXED_BLOCKS) : 1;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    const bool parallel_blocks = (nblocks > 1) && (max_threads > 1);
    std::vector<double> block_res;
    std::vector<std::vector<double>> block_dres;
    std::vector<std::vector<double>> block_d2res;
    if (parallel_blocks) {
        block_res.assign(nblocks, 0.0);
        MYIF(deriv > 0) {
            block_dres.resize(nblocks);
        }
        MYIF(deriv > 1) {
            block_d2res.resize(nblocks);
        }
    }

#pragma omp parallel if(parallel_blocks)
    {
        // Scratch vectors for this thread, sized for the requested derivative order only.
        AlignedPaddedVec dx_ds_ij0, dx_ds_ij1, dx_ds_ij2;
        AlignedPaddedVec dxphi_ds_ij0, dxphi_ds_ij1, dxphi_ds_ij2;
        AlignedPaddedVec dxtheta_ds_ij0, dxtheta_ds_ij1, dxtheta_ds_ij2;
        AlignedPaddedVec drtilij0, drtilij1, drtilij2;
        AlignedPaddedVec dresij0, dresij1, dresij2;
        AlignedPaddedVec dw_ij;
        AlignedPaddedVec dtang_ij0, dtang_ij1, dtang_ij2;
        AlignedPaddedVec dB2_ij, dBij0, dBij1, dBij2, dmodB_ij;

        MYIF(deriv > 0) {
            if (!use_direct_row_major_deriv1) {
                dx_ds_ij0 = AlignedPaddedVec(ndofs, 0);
                dx_ds_ij1 = AlignedPaddedVec(ndofs, 0);
                dx_ds_ij2 = AlignedPaddedVec(ndofs, 0);
                dxphi_ds_ij0 = AlignedPaddedVec(ndofs, 0);
                dxphi_ds_ij1 = AlignedPaddedVec(ndofs, 0);
                dxphi_ds_ij2 = AlignedPaddedVec(ndofs, 0);
                dxtheta_ds_ij0 = AlignedPaddedVec(ndofs, 0);
                dxtheta_ds_ij1 = AlignedPaddedVec(ndofs, 0);
                dxtheta_ds_ij2 = AlignedPaddedVec(ndofs, 0);
            }
        }
        MYIF(deriv > 1) {
            drtilij0 = AlignedPaddedVec(dim, 0);
            drtilij1 = AlignedPaddedVec(dim, 0);
            drtilij2 = AlignedPaddedVec(dim, 0);
            dresij0 = AlignedPaddedVec(dim, 0);
            dresij1 = AlignedPaddedVec(dim, 0);
            dresij2 = AlignedPaddedVec(dim, 0);
            dw_ij = AlignedPaddedVec(dim, 0);
            dtang_ij0 = AlignedPaddedVec(dim, 0);
            dtang_ij1 = AlignedPaddedVec(dim, 0);
            dtang_ij2 = AlignedPaddedVec(dim, 0);
            dB2_ij = AlignedPaddedVec(dim, 0);
            dBij0 = AlignedPaddedVec(dim, 0);
            dBij1 = AlignedPaddedVec(dim, 0);
            dBij2 = AlignedPaddedVec(dim, 0);
            dmodB_ij = AlignedPaddedVec(dim, 0);
        }

        simd_t it(iota);
        simd_t GG(G);

        // With one thread, a single accumulator is cleared and reused for every block, so only
        // one dim x dim buffer exists; the blocks are still added in the order 0, ..., nblocks-1.
        std::vector<double> reused_dres;
        std::vector<double> reused_d2res;
        if (!parallel_blocks) {
            MYIF(deriv > 0) {
                reused_dres.assign(dim, 0.0);
            }
            MYIF(deriv > 1) {
                reused_d2res.assign(dim * dim, 0.0);
            }
        }

#pragma omp for schedule(static)
        for (int b = 0; b < nblocks; ++b) {
            const int idx_begin = static_cast<int>((static_cast<long long>(npts) * b) / nblocks);
            const int idx_end = static_cast<int>((static_cast<long long>(npts) * (b + 1)) / nblocks);

            double local_res = 0.0;
            std::vector<double> owned_dres;
            std::vector<double> owned_d2res;
            if (parallel_blocks) {
                MYIF(deriv > 0) {
                    owned_dres.assign(dim, 0.0);
                }
                MYIF(deriv > 1) {
                    owned_d2res.assign(dim * dim, 0.0);
                }
            } else {
                MYIF(deriv > 0) {
                    std::fill(reused_dres.begin(), reused_dres.end(), 0.0);
                }
                MYIF(deriv > 1) {
                    std::fill(reused_d2res.begin(), reused_d2res.end(), 0.0);
                }
            }
            std::vector<double>& local_dres = parallel_blocks ? owned_dres : reused_dres;
            std::vector<double>& local_d2res = parallel_blocks ? owned_d2res : reused_d2res;

            for (int idx = idx_begin; idx < idx_end; ++idx) {
                int i = idx / ntheta;
                int j = idx % ntheta;

                double B0 = B(i, j, 0);
                double B1 = B(i, j, 1);
                double B2_c = B(i, j, 2);
                double B2ij = B0*B0 + B1*B1 + B2_c*B2_c;
                double rB2ij = 1.0 / B2ij;
                double wij = weight_inv_modB ? sqrt(rB2ij) : 1.0;
                double modB_ij = sqrt(B2ij);
                double powrmodBijthree = wij*wij*wij;

                double xtheta0 = xtheta(i, j, 0);
                double xtheta1 = xtheta(i, j, 1);
                double xtheta2 = xtheta(i, j, 2);
                double tang_ij0 = xphi(i, j, 0) + iota * xtheta0;
                double tang_ij1 = xphi(i, j, 1) + iota * xtheta1;
                double tang_ij2 = xphi(i, j, 2) + iota * xtheta2;

                double resij0 = G * B0 - B2ij * tang_ij0;
                double resij1 = G * B1 - B2ij * tang_ij1;
                double resij2 = G * B2_c - B2ij * tang_ij2;

                double rtil_ij0 = resij0 * wij;
                double rtil_ij1 = resij1 * wij;
                double rtil_ij2 = resij2 * wij;

                local_res += 0.5 * (rtil_ij0*rtil_ij0 + rtil_ij1*rtil_ij1 + rtil_ij2*rtil_ij2);

                MYIF(deriv > 0) {
                    simd_t Bij0(B0);
                    simd_t Bij1(B1);
                    simd_t Bij2(B2_c);

                    double dB00 = dB_dx(i, j, 0, 0), dB10 = dB_dx(i, j, 1, 0), dB20 = dB_dx(i, j, 2, 0);
                    double dB01 = dB_dx(i, j, 0, 1), dB11 = dB_dx(i, j, 1, 1), dB21 = dB_dx(i, j, 2, 1);
                    double dB02 = dB_dx(i, j, 0, 2), dB12 = dB_dx(i, j, 1, 2), dB22 = dB_dx(i, j, 2, 2);

                    simd_t dB_dxij00(dB00), dB_dxij10(dB10), dB_dxij20(dB20);
                    simd_t dB_dxij01(dB01), dB_dxij11(dB11), dB_dxij21(dB21);
                    simd_t dB_dxij02(dB02), dB_dxij12(dB12), dB_dxij22(dB22);

                    simd_t bw_ij(wij);
                    simd_t btang_ij0(tang_ij0);
                    simd_t btang_ij1(tang_ij1);
                    simd_t btang_ij2(tang_ij2);

                    simd_t brtil_ij0(rtil_ij0);
                    simd_t brtil_ij1(rtil_ij1);
                    simd_t brtil_ij2(rtil_ij2);

                    MYIF(deriv == 1) {
                        if (use_direct_row_major_deriv1) {
                            const double* p_dx0 = &dx_ds(i, j, 0, 0);
                            const double* p_dx1 = &dx_ds(i, j, 1, 0);
                            const double* p_dx2 = &dx_ds(i, j, 2, 0);
                            const double* p_dxp0 = &dxphi_ds(i, j, 0, 0);
                            const double* p_dxp1 = &dxphi_ds(i, j, 1, 0);
                            const double* p_dxp2 = &dxphi_ds(i, j, 2, 0);
                            const double* p_dxt0 = &dxtheta_ds(i, j, 0, 0);
                            const double* p_dxt1 = &dxtheta_ds(i, j, 1, 0);
                            const double* p_dxt2 = &dxtheta_ds(i, j, 2, 0);

                            size_t m = 0;
                            const size_t ndofs_simd = (ndofs / simd_size) * simd_size;
                            for (; m < ndofs_simd; m += simd_size) {
                                simd_t dx_ds_ij0m = xs::load_unaligned(p_dx0 + m);
                                simd_t dx_ds_ij1m = xs::load_unaligned(p_dx1 + m);
                                simd_t dx_ds_ij2m = xs::load_unaligned(p_dx2 + m);

                                simd_t dxphi_ds_ij0m = xs::load_unaligned(p_dxp0 + m);
                                simd_t dxphi_ds_ij1m = xs::load_unaligned(p_dxp1 + m);
                                simd_t dxphi_ds_ij2m = xs::load_unaligned(p_dxp2 + m);

                                simd_t dxtheta_ds_ij0m = xs::load_unaligned(p_dxt0 + m);
                                simd_t dxtheta_ds_ij1m = xs::load_unaligned(p_dxt1 + m);
                                simd_t dxtheta_ds_ij2m = xs::load_unaligned(p_dxt2 + m);

                                auto dBij0m = xsimd::fma(dB_dxij00, dx_ds_ij0m, xsimd::fma(dB_dxij10, dx_ds_ij1m, dB_dxij20 * dx_ds_ij2m));
                                auto dBij1m = xsimd::fma(dB_dxij01, dx_ds_ij0m, xsimd::fma(dB_dxij11, dx_ds_ij1m, dB_dxij21 * dx_ds_ij2m));
                                auto dBij2m = xsimd::fma(dB_dxij02, dx_ds_ij0m, xsimd::fma(dB_dxij12, dx_ds_ij1m, dB_dxij22 * dx_ds_ij2m));

                                auto dB2_ijm = 2.0 * (Bij0 * dBij0m + Bij1 * dBij1m + Bij2 * dBij2m);
                                auto tang_ij0m = xsimd::fma(it, dxtheta_ds_ij0m, dxphi_ds_ij0m);
                                auto tang_ij1m = xsimd::fma(it, dxtheta_ds_ij1m, dxphi_ds_ij1m);
                                auto tang_ij2m = xsimd::fma(it, dxtheta_ds_ij2m, dxphi_ds_ij2m);

                                auto dresij0m = xsimd::fms(GG, dBij0m, xsimd::fma(dB2_ijm, btang_ij0, B2ij * tang_ij0m));
                                auto dresij1m = xsimd::fms(GG, dBij1m, xsimd::fma(dB2_ijm, btang_ij1, B2ij * tang_ij1m));
                                auto dresij2m = xsimd::fms(GG, dBij2m, xsimd::fma(dB2_ijm, btang_ij2, B2ij * tang_ij2m));

                                auto dmodB_ijm = 0.5 * dB2_ijm * wij;
                                auto dw_ijm = weight_inv_modB ? -dmodB_ijm * rB2ij : simd_t(0.0);
                                auto drtil_ij0m = xsimd::fma(dresij0m, bw_ij, dw_ijm * resij0);
                                auto drtil_ij1m = xsimd::fma(dresij1m, bw_ij, dw_ijm * resij1);
                                auto drtil_ij2m = xsimd::fma(dresij2m, bw_ij, dw_ijm * resij2);

                                auto dresm = xsimd::fma(brtil_ij0, drtil_ij0m, xsimd::fma(brtil_ij1, drtil_ij1m, brtil_ij2 * drtil_ij2m));
                                auto acc = xs::load_unaligned(&local_dres[m]) + dresm;
                                xs::store_unaligned(&local_dres[m], acc);
                            }
                            for (; m < ndofs; ++m) {
                                double dx0m = p_dx0[m], dx1m = p_dx1[m], dx2m = p_dx2[m];
                                double dBij0m = dB00 * dx0m + dB10 * dx1m + dB20 * dx2m;
                                double dBij1m = dB01 * dx0m + dB11 * dx1m + dB21 * dx2m;
                                double dBij2m = dB02 * dx0m + dB12 * dx1m + dB22 * dx2m;
                                double dB2_ijm = 2.0 * (B0 * dBij0m + B1 * dBij1m + B2_c * dBij2m);
                                double tang_ij0m = iota * p_dxt0[m] + p_dxp0[m];
                                double tang_ij1m = iota * p_dxt1[m] + p_dxp1[m];
                                double tang_ij2m = iota * p_dxt2[m] + p_dxp2[m];
                                double dresij0m = G * dBij0m - (dB2_ijm * tang_ij0 + B2ij * tang_ij0m);
                                double dresij1m = G * dBij1m - (dB2_ijm * tang_ij1 + B2ij * tang_ij1m);
                                double dresij2m = G * dBij2m - (dB2_ijm * tang_ij2 + B2ij * tang_ij2m);
                                double dmodB_ijm = 0.5 * dB2_ijm * wij;
                                double dw_ijm = weight_inv_modB ? -dmodB_ijm * rB2ij : 0.0;
                                double drtil_ij0m = dresij0m * wij + dw_ijm * resij0;
                                double drtil_ij1m = dresij1m * wij + dw_ijm * resij1;
                                double drtil_ij2m = dresij2m * wij + dw_ijm * resij2;
                                local_dres[m] += rtil_ij0 * drtil_ij0m + rtil_ij1 * drtil_ij1m + rtil_ij2 * drtil_ij2m;
                            }
                        } else {
                            for (size_t m = 0; m < ndofs; ++m) {
                                dx_ds_ij0[m] = dx_ds(i, j, 0, m);
                                dx_ds_ij1[m] = dx_ds(i, j, 1, m);
                                dx_ds_ij2[m] = dx_ds(i, j, 2, m);
                                dxphi_ds_ij0[m] = dxphi_ds(i, j, 0, m);
                                dxphi_ds_ij1[m] = dxphi_ds(i, j, 1, m);
                                dxphi_ds_ij2[m] = dxphi_ds(i, j, 2, m);
                                dxtheta_ds_ij0[m] = dxtheta_ds(i, j, 0, m);
                                dxtheta_ds_ij1[m] = dxtheta_ds(i, j, 1, m);
                                dxtheta_ds_ij2[m] = dxtheta_ds(i, j, 2, m);
                            }
                            for (size_t m = 0; m < ndofs; m += simd_size) {
                                simd_t dx_ds_ij0m = xs::load_aligned(&dx_ds_ij0[m]);
                                simd_t dx_ds_ij1m = xs::load_aligned(&dx_ds_ij1[m]);
                                simd_t dx_ds_ij2m = xs::load_aligned(&dx_ds_ij2[m]);
                                simd_t dxphi_ds_ij0m = xs::load_aligned(&dxphi_ds_ij0[m]);
                                simd_t dxphi_ds_ij1m = xs::load_aligned(&dxphi_ds_ij1[m]);
                                simd_t dxphi_ds_ij2m = xs::load_aligned(&dxphi_ds_ij2[m]);
                                simd_t dxtheta_ds_ij0m = xs::load_aligned(&dxtheta_ds_ij0[m]);
                                simd_t dxtheta_ds_ij1m = xs::load_aligned(&dxtheta_ds_ij1[m]);
                                simd_t dxtheta_ds_ij2m = xs::load_aligned(&dxtheta_ds_ij2[m]);

                                auto dBij0m = xsimd::fma(dB_dxij00, dx_ds_ij0m, xsimd::fma(dB_dxij10, dx_ds_ij1m, dB_dxij20 * dx_ds_ij2m));
                                auto dBij1m = xsimd::fma(dB_dxij01, dx_ds_ij0m, xsimd::fma(dB_dxij11, dx_ds_ij1m, dB_dxij21 * dx_ds_ij2m));
                                auto dBij2m = xsimd::fma(dB_dxij02, dx_ds_ij0m, xsimd::fma(dB_dxij12, dx_ds_ij1m, dB_dxij22 * dx_ds_ij2m));
                                auto dB2_ijm = 2.0 * (Bij0 * dBij0m + Bij1 * dBij1m + Bij2 * dBij2m);
                                auto tang_ij0m = xsimd::fma(it, dxtheta_ds_ij0m, dxphi_ds_ij0m);
                                auto tang_ij1m = xsimd::fma(it, dxtheta_ds_ij1m, dxphi_ds_ij1m);
                                auto tang_ij2m = xsimd::fma(it, dxtheta_ds_ij2m, dxphi_ds_ij2m);
                                auto dresij0m = xsimd::fms(GG, dBij0m, xsimd::fma(dB2_ijm, btang_ij0, B2ij * tang_ij0m));
                                auto dresij1m = xsimd::fms(GG, dBij1m, xsimd::fma(dB2_ijm, btang_ij1, B2ij * tang_ij1m));
                                auto dresij2m = xsimd::fms(GG, dBij2m, xsimd::fma(dB2_ijm, btang_ij2, B2ij * tang_ij2m));
                                auto dmodB_ijm = 0.5 * dB2_ijm * wij;
                                auto dw_ijm = weight_inv_modB ? -dmodB_ijm * rB2ij : simd_t(0.0);
                                auto drtil_ij0m = xsimd::fma(dresij0m, bw_ij, dw_ijm * resij0);
                                auto drtil_ij1m = xsimd::fma(dresij1m, bw_ij, dw_ijm * resij1);
                                auto drtil_ij2m = xsimd::fma(dresij2m, bw_ij, dw_ijm * resij2);
                                auto dresm = xsimd::fma(brtil_ij0, drtil_ij0m, xsimd::fma(brtil_ij1, drtil_ij1m, brtil_ij2 * drtil_ij2m));
                                size_t jjlimit = std::min(simd_size, ndofs - m);
                                alignas(xs::default_arch::alignment()) double dresm_arr[simd_size];
                                dresm.store_aligned(dresm_arr);
                                for (size_t jj = 0; jj < jjlimit; ++jj) {
                                    local_dres[m + jj] += dresm_arr[jj];
                                }
                            }
                        }
                    } else {
                        for (size_t m = 0; m < ndofs; ++m) {
                            dx_ds_ij0[m] = dx_ds(i, j, 0, m);
                            dx_ds_ij1[m] = dx_ds(i, j, 1, m);
                            dx_ds_ij2[m] = dx_ds(i, j, 2, m);

                            dxphi_ds_ij0[m] = dxphi_ds(i, j, 0, m);
                            dxphi_ds_ij1[m] = dxphi_ds(i, j, 1, m);
                            dxphi_ds_ij2[m] = dxphi_ds(i, j, 2, m);

                            dxtheta_ds_ij0[m] = dxtheta_ds(i, j, 0, m);
                            dxtheta_ds_ij1[m] = dxtheta_ds(i, j, 1, m);
                            dxtheta_ds_ij2[m] = dxtheta_ds(i, j, 2, m);
                        }

                        for (size_t m = 0; m < ndofs; m += simd_size) {
                            simd_t dx_ds_ij0m = xs::load_aligned(&dx_ds_ij0[m]);
                            simd_t dx_ds_ij1m = xs::load_aligned(&dx_ds_ij1[m]);
                            simd_t dx_ds_ij2m = xs::load_aligned(&dx_ds_ij2[m]);

                            simd_t dxphi_ds_ij0m = xs::load_aligned(&dxphi_ds_ij0[m]);
                            simd_t dxphi_ds_ij1m = xs::load_aligned(&dxphi_ds_ij1[m]);
                            simd_t dxphi_ds_ij2m = xs::load_aligned(&dxphi_ds_ij2[m]);

                            simd_t dxtheta_ds_ij0m = xs::load_aligned(&dxtheta_ds_ij0[m]);
                            simd_t dxtheta_ds_ij1m = xs::load_aligned(&dxtheta_ds_ij1[m]);
                            simd_t dxtheta_ds_ij2m = xs::load_aligned(&dxtheta_ds_ij2[m]);

                            auto dBij0m = xsimd::fma(dB_dxij00, dx_ds_ij0m, xsimd::fma(dB_dxij10, dx_ds_ij1m, dB_dxij20 * dx_ds_ij2m));
                            auto dBij1m = xsimd::fma(dB_dxij01, dx_ds_ij0m, xsimd::fma(dB_dxij11, dx_ds_ij1m, dB_dxij21 * dx_ds_ij2m));
                            auto dBij2m = xsimd::fma(dB_dxij02, dx_ds_ij0m, xsimd::fma(dB_dxij12, dx_ds_ij1m, dB_dxij22 * dx_ds_ij2m));

                            auto dB2_ijm = 2.0 * (Bij0 * dBij0m + Bij1 * dBij1m + Bij2 * dBij2m);
                            auto tang_ij0m = xsimd::fma(it, dxtheta_ds_ij0m, dxphi_ds_ij0m);
                            auto tang_ij1m = xsimd::fma(it, dxtheta_ds_ij1m, dxphi_ds_ij1m);
                            auto tang_ij2m = xsimd::fma(it, dxtheta_ds_ij2m, dxphi_ds_ij2m);

                            auto dresij0m = xsimd::fms(GG, dBij0m, xsimd::fma(dB2_ijm, btang_ij0, B2ij * tang_ij0m));
                            auto dresij1m = xsimd::fms(GG, dBij1m, xsimd::fma(dB2_ijm, btang_ij1, B2ij * tang_ij1m));
                            auto dresij2m = xsimd::fms(GG, dBij2m, xsimd::fma(dB2_ijm, btang_ij2, B2ij * tang_ij2m));

                            auto dmodB_ijm = 0.5 * dB2_ijm * wij;
                            auto dw_ijm = weight_inv_modB ? -dmodB_ijm * rB2ij : simd_t(0.0);
                            auto drtil_ij0m = xsimd::fma(dresij0m, bw_ij, dw_ijm * resij0);
                            auto drtil_ij1m = xsimd::fma(dresij1m, bw_ij, dw_ijm * resij1);
                            auto drtil_ij2m = xsimd::fma(dresij2m, bw_ij, dw_ijm * resij2);

                            // sum_k (r_k grad r_k)
                            auto dresm = xsimd::fma(brtil_ij0, drtil_ij0m, xsimd::fma(brtil_ij1, drtil_ij1m, brtil_ij2 * drtil_ij2m));

                            // The scratch vectors are padded to a multiple of simd_size, so whole batches fit.
                            drtil_ij0m.store_aligned(&drtilij0[m]);
                            drtil_ij1m.store_aligned(&drtilij1[m]);
                            drtil_ij2m.store_aligned(&drtilij2[m]);

                            dB2_ijm.store_aligned(&dB2_ij[m]);
                            tang_ij0m.store_aligned(&dtang_ij0[m]);
                            tang_ij1m.store_aligned(&dtang_ij1[m]);
                            tang_ij2m.store_aligned(&dtang_ij2[m]);
                            dresij0m.store_aligned(&dresij0[m]);
                            dresij1m.store_aligned(&dresij1[m]);
                            dresij2m.store_aligned(&dresij2[m]);

                            dBij0m.store_aligned(&dBij0[m]);
                            dBij1m.store_aligned(&dBij1[m]);
                            dBij2m.store_aligned(&dBij2[m]);

                            dw_ijm.store_aligned(&dw_ij[m]);
                            dmodB_ijm.store_aligned(&dmodB_ij[m]);

                            // local_dres is not padded: add only the valid lanes of the last batch.
                            alignas(xs::default_arch::alignment()) double dresm_arr[simd_size];
                            dresm.store_aligned(dresm_arr);
                            size_t jjlimit = std::min(simd_size, ndofs - m);
                            for (size_t jj = 0; jj < jjlimit; ++jj) {
                                local_dres[m + jj] += dresm_arr[jj];
                            }
                        }
                    }

                    double dres_ij0iota = -B2ij * xtheta0;
                    double dres_ij1iota = -B2ij * xtheta1;
                    double dres_ij2iota = -B2ij * xtheta2;

                    double drtil_ij0iota = dres_ij0iota * wij;
                    double drtil_ij1iota = dres_ij1iota * wij;
                    double drtil_ij2iota = dres_ij2iota * wij;
                    local_dres[ndofs + 0] += rtil_ij0 * drtil_ij0iota + rtil_ij1 * drtil_ij1iota + rtil_ij2 * drtil_ij2iota;

                    double dres_ij0_dG = B0;
                    double dres_ij1_dG = B1;
                    double dres_ij2_dG = B2_c;

                    double drtil_ij0_dG = wij * dres_ij0_dG;
                    double drtil_ij1_dG = wij * dres_ij1_dG;
                    double drtil_ij2_dG = wij * dres_ij2_dG;
                    local_dres[ndofs + 1] += rtil_ij0 * drtil_ij0_dG + rtil_ij1 * drtil_ij1_dG + rtil_ij2 * drtil_ij2_dG;

                    MYIF(deriv > 1) {
                        drtilij0[ndofs + 0] = drtil_ij0iota;
                        drtilij1[ndofs + 0] = drtil_ij1iota;
                        drtilij2[ndofs + 0] = drtil_ij2iota;
                        drtilij0[ndofs + 1] = drtil_ij0_dG;
                        drtilij1[ndofs + 1] = drtil_ij1_dG;
                        drtilij2[ndofs + 1] = drtil_ij2_dG;

                        // outer product d_rij0_dm (x) d_rij0_dm
                        for (size_t m = 0; m < dim; m += simd_size) {
                            simd_t drtilij0_dm = xs::load_aligned(&drtilij0[m]);
                            simd_t drtilij1_dm = xs::load_aligned(&drtilij1[m]);
                            simd_t drtilij2_dm = xs::load_aligned(&drtilij2[m]);
                            size_t jjlimit = std::min(simd_size, dim - m);
                            for (size_t n = m; n < dim; ++n) {
                                simd_t drtilij0_dn(drtilij0[n]);
                                simd_t drtilij1_dn(drtilij1[n]);
                                simd_t drtilij2_dn(drtilij2[n]);
                                simd_t d2res_mn = drtilij0_dm * drtilij0_dn + drtilij1_dm * drtilij1_dn + drtilij2_dm * drtilij2_dn;

                                alignas(xs::default_arch::alignment()) double d2res_mn_arr[simd_size];
                                d2res_mn.store_aligned(d2res_mn_arr);
                                for (size_t jj = 0; jj < jjlimit; ++jj) {
                                    local_d2res[(m + jj) * dim + n] += d2res_mn_arr[jj];
                                }
                            }
                        }

                        // second field derivatives at this quadrature point, read once
                        double H000 = d2B_dx2(i, j, 0, 0, 0), H001 = d2B_dx2(i, j, 0, 0, 1), H002 = d2B_dx2(i, j, 0, 0, 2);
                        double H100 = d2B_dx2(i, j, 1, 0, 0), H101 = d2B_dx2(i, j, 1, 0, 1), H102 = d2B_dx2(i, j, 1, 0, 2);
                        double H200 = d2B_dx2(i, j, 2, 0, 0), H201 = d2B_dx2(i, j, 2, 0, 1), H202 = d2B_dx2(i, j, 2, 0, 2);

                        double H010 = d2B_dx2(i, j, 0, 1, 0), H011 = d2B_dx2(i, j, 0, 1, 1), H012 = d2B_dx2(i, j, 0, 1, 2);
                        double H110 = d2B_dx2(i, j, 1, 1, 0), H111 = d2B_dx2(i, j, 1, 1, 1), H112 = d2B_dx2(i, j, 1, 1, 2);
                        double H210 = d2B_dx2(i, j, 2, 1, 0), H211 = d2B_dx2(i, j, 2, 1, 1), H212 = d2B_dx2(i, j, 2, 1, 2);

                        double H020 = d2B_dx2(i, j, 0, 2, 0), H021 = d2B_dx2(i, j, 0, 2, 1), H022 = d2B_dx2(i, j, 0, 2, 2);
                        double H120 = d2B_dx2(i, j, 1, 2, 0), H121 = d2B_dx2(i, j, 1, 2, 1), H122 = d2B_dx2(i, j, 1, 2, 2);
                        double H220 = d2B_dx2(i, j, 2, 2, 0), H221 = d2B_dx2(i, j, 2, 2, 1), H222 = d2B_dx2(i, j, 2, 2, 2);

                        // rij * d2rij_dmn
                        for (size_t m = 0; m < ndofs; m += simd_size) {
                            simd_t dx_ds_ij0m = xsimd::load_aligned(&dx_ds_ij0[m]);
                            simd_t dx_ds_ij1m = xsimd::load_aligned(&dx_ds_ij1[m]);
                            simd_t dx_ds_ij2m = xsimd::load_aligned(&dx_ds_ij2[m]);

                            simd_t dxtheta_ds_ij0m = xsimd::load_aligned(&dxtheta_ds_ij0[m]);
                            simd_t dxtheta_ds_ij1m = xsimd::load_aligned(&dxtheta_ds_ij1[m]);
                            simd_t dxtheta_ds_ij2m = xsimd::load_aligned(&dxtheta_ds_ij2[m]);

                            simd_t dBij0m = xsimd::load_aligned(&dBij0[m]);
                            simd_t dBij1m = xsimd::load_aligned(&dBij1[m]);
                            simd_t dBij2m = xsimd::load_aligned(&dBij2[m]);

                            simd_t dB2_ijm = xsimd::load_aligned(&dB2_ij[m]);
                            simd_t dmodB_ijm = xsimd::load_aligned(&dmodB_ij[m]);
                            simd_t dw_ijm = xsimd::load_aligned(&dw_ij[m]);

                            simd_t dresij0m = xsimd::load_aligned(&dresij0[m]);
                            simd_t dresij1m = xsimd::load_aligned(&dresij1[m]);
                            simd_t dresij2m = xsimd::load_aligned(&dresij2[m]);

                            simd_t dtang_ij0m = xsimd::load_aligned(&dtang_ij0[m]);
                            simd_t dtang_ij1m = xsimd::load_aligned(&dtang_ij1[m]);
                            simd_t dtang_ij2m = xsimd::load_aligned(&dtang_ij2[m]);

                            // contract d2B_dx2 with dx_ds(m) once per m, outside the n loop
                            simd_t M00 = xsimd::fma(simd_t(H000), dx_ds_ij0m, xsimd::fma(simd_t(H100), dx_ds_ij1m, simd_t(H200) * dx_ds_ij2m));
                            simd_t M01 = xsimd::fma(simd_t(H001), dx_ds_ij0m, xsimd::fma(simd_t(H101), dx_ds_ij1m, simd_t(H201) * dx_ds_ij2m));
                            simd_t M02 = xsimd::fma(simd_t(H002), dx_ds_ij0m, xsimd::fma(simd_t(H102), dx_ds_ij1m, simd_t(H202) * dx_ds_ij2m));

                            simd_t M10 = xsimd::fma(simd_t(H010), dx_ds_ij0m, xsimd::fma(simd_t(H110), dx_ds_ij1m, simd_t(H210) * dx_ds_ij2m));
                            simd_t M11 = xsimd::fma(simd_t(H011), dx_ds_ij0m, xsimd::fma(simd_t(H111), dx_ds_ij1m, simd_t(H211) * dx_ds_ij2m));
                            simd_t M12 = xsimd::fma(simd_t(H012), dx_ds_ij0m, xsimd::fma(simd_t(H112), dx_ds_ij1m, simd_t(H212) * dx_ds_ij2m));

                            simd_t M20 = xsimd::fma(simd_t(H020), dx_ds_ij0m, xsimd::fma(simd_t(H120), dx_ds_ij1m, simd_t(H220) * dx_ds_ij2m));
                            simd_t M21 = xsimd::fma(simd_t(H021), dx_ds_ij0m, xsimd::fma(simd_t(H121), dx_ds_ij1m, simd_t(H221) * dx_ds_ij2m));
                            simd_t M22 = xsimd::fma(simd_t(H022), dx_ds_ij0m, xsimd::fma(simd_t(H122), dx_ds_ij1m, simd_t(H222) * dx_ds_ij2m));

                            size_t jjlimit = std::min(simd_size, ndofs - m);
                            for (size_t n = m; n < ndofs; ++n) {
                                simd_t dxn0(dx_ds_ij0[n]);
                                simd_t dxn1(dx_ds_ij1[n]);
                                simd_t dxn2(dx_ds_ij2[n]);

                                simd_t d2Bij0_mn = xsimd::fma(M00, dxn0, xsimd::fma(M10, dxn1, M20 * dxn2));
                                simd_t d2Bij1_mn = xsimd::fma(M01, dxn0, xsimd::fma(M11, dxn1, M21 * dxn2));
                                simd_t d2Bij2_mn = xsimd::fma(M02, dxn0, xsimd::fma(M12, dxn1, M22 * dxn2));

                                auto d2B2_ijmn = 2.0 * (dBij0m * dBij0[n] + dBij1m * dBij1[n] + dBij2m * dBij2[n]
                                    + B0 * d2Bij0_mn + B1 * d2Bij1_mn + B2_c * d2Bij2_mn);
                                auto term1_0 = -dtang_ij0[n] * dB2_ijm;
                                auto term1_1 = -dtang_ij1[n] * dB2_ijm;
                                auto term1_2 = -dtang_ij2[n] * dB2_ijm;

                                auto term2_0 = -dtang_ij0m * dB2_ij[n];
                                auto term2_1 = -dtang_ij1m * dB2_ij[n];
                                auto term2_2 = -dtang_ij2m * dB2_ij[n];

                                auto term3_0 = -tang_ij0 * d2B2_ijmn;
                                auto term3_1 = -tang_ij1 * d2B2_ijmn;
                                auto term3_2 = -tang_ij2 * d2B2_ijmn;

                                auto d2res_ij0mn = xsimd::fma(GG, d2Bij0_mn, term1_0) + term2_0 + term3_0;
                                auto d2res_ij1mn = xsimd::fma(GG, d2Bij1_mn, term1_1) + term2_1 + term3_1;
                                auto d2res_ij2mn = xsimd::fma(GG, d2Bij2_mn, term1_2) + term2_2 + term3_2;

                                auto d2modB_ijmn = (2.0 * B2ij * d2B2_ijmn - dB2_ijm * dB2_ij[n]) * powrmodBijthree / 4.0;
                                auto d2wij_mn = weight_inv_modB ? (2.0 * dmodB_ijm * dmodB_ij[n] - modB_ij * d2modB_ijmn) * powrmodBijthree : simd_t(0.0);

                                auto d2rtil_0mn = dresij0m * dw_ij[n] + dresij0[n] * dw_ijm + d2res_ij0mn * wij + resij0 * d2wij_mn;
                                auto d2rtil_1mn = dresij1m * dw_ij[n] + dresij1[n] * dw_ijm + d2res_ij1mn * wij + resij1 * d2wij_mn;
                                auto d2rtil_2mn = dresij2m * dw_ij[n] + dresij2[n] * dw_ijm + d2res_ij2mn * wij + resij2 * d2wij_mn;

                                auto d2res_mn = rtil_ij0 * d2rtil_0mn + rtil_ij1 * d2rtil_1mn + rtil_ij2 * d2rtil_2mn;

                                alignas(xs::default_arch::alignment()) double d2res_mn_arr[simd_size];
                                d2res_mn.store_aligned(d2res_mn_arr);
                                for (size_t jj = 0; jj < jjlimit; ++jj) {
                                    local_d2res[(m + jj) * dim + n] += d2res_mn_arr[jj];
                                }
                            }

                            auto d2res_ij0miota = -(dB2_ijm * xtheta0 + B2ij * dxtheta_ds_ij0m);
                            auto d2res_ij1miota = -(dB2_ijm * xtheta1 + B2ij * dxtheta_ds_ij1m);
                            auto d2res_ij2miota = -(dB2_ijm * xtheta2 + B2ij * dxtheta_ds_ij2m);

                            auto d2rtil_ij0miota = d2res_ij0miota * wij + dres_ij0iota * dw_ijm;
                            auto d2rtil_ij1miota = d2res_ij1miota * wij + dres_ij1iota * dw_ijm;
                            auto d2rtil_ij2miota = d2res_ij2miota * wij + dres_ij2iota * dw_ijm;
                            auto d2res_miota = rtil_ij0 * d2rtil_ij0miota + rtil_ij1 * d2rtil_ij1miota + rtil_ij2 * d2rtil_ij2miota;

                            alignas(xs::default_arch::alignment()) double d2res_miota_arr[simd_size];
                            d2res_miota.store_aligned(d2res_miota_arr);
                            for (size_t jj = 0; jj < jjlimit; ++jj) {
                                local_d2res[(m + jj) * dim + ndofs] += d2res_miota_arr[jj];
                            }

                            auto d2rtil_ij0mG = dBij0m * wij + dres_ij0_dG * dw_ijm;
                            auto d2rtil_ij1mG = dBij1m * wij + dres_ij1_dG * dw_ijm;
                            auto d2rtil_ij2mG = dBij2m * wij + dres_ij2_dG * dw_ijm;
                            auto d2res_mG = rtil_ij0 * d2rtil_ij0mG + rtil_ij1 * d2rtil_ij1mG + rtil_ij2 * d2rtil_ij2mG;

                            alignas(xs::default_arch::alignment()) double d2res_mG_arr[simd_size];
                            d2res_mG.store_aligned(d2res_mG_arr);
                            for (size_t jj = 0; jj < jjlimit; ++jj) {
                                local_d2res[(m + jj) * dim + ndofs + 1] += d2res_mG_arr[jj];
                            }
                        }
                    }
                }
            }

            if (parallel_blocks) {
                block_res[b] = local_res;
                MYIF(deriv > 0) {
                    block_dres[b] = std::move(owned_dres);
                }
                MYIF(deriv > 1) {
                    block_d2res[b] = std::move(owned_d2res);
                }
            } else {
                res += local_res;
                MYIF(deriv > 0) {
                    for (size_t m = 0; m < dim; ++m) {
                        dres(m) += local_dres[m];
                    }
                }
                MYIF(deriv > 1) {
                    for (size_t m = 0; m < dim; ++m) {
                        const size_t row_off = m * dim;
                        for (size_t n = m; n < dim; ++n) {
                            d2res(m, n) += local_d2res[row_off + n];
                        }
                    }
                }
            }
        }
    }

    // Add the block sums in block order. The blocks do not depend on the number of
    // threads, so neither does the result.
    if (parallel_blocks) {
        for (int b = 0; b < nblocks; ++b) {
            res += block_res[b];
        }
        MYIF(deriv > 0) {
            for (int b = 0; b < nblocks; ++b) {
                const auto& bd = block_dres[b];
                for (size_t m = 0; m < dim; ++m) {
                    dres(m) += bd[m];
                }
            }
        }
        MYIF(deriv > 1) {
            for (int b = 0; b < nblocks; ++b) {
                const auto& bh = block_d2res[b];
                for (size_t m = 0; m < dim; ++m) {
                    const size_t row_off = m * dim;
                    for (size_t n = m; n < dim; ++n) {
                        d2res(m, n) += bh[row_off + n];
                    }
                }
            }
        }
    }
    MYIF(deriv > 1) {
        // symmetrize the Hessian
        for (size_t m = 0; m < dim; ++m) {
            for (size_t n = m + 1; n < dim; ++n) {
                d2res(n, m) = d2res(m, n);
            }
        }
    }
}

#else
template<class T, int deriv> void boozer_residual_impl(double G, double iota, T& B, T& dB_dx, T& d2B_dx2, T& xphi, T& xtheta, T& dx_ds, T& dxphi_ds, T& dxtheta_ds, double& res, T& dres, T& d2res, size_t ndofs, bool weight_inv_modB){
    int nphi = xphi.shape(0);
    int ntheta = xtheta.shape(1);
    int npts = nphi * ntheta;
    if (npts == 0) {
        return;
    }

    const size_t dim = ndofs + 2;
    constexpr int FIXED_BLOCKS = 16;
    const int nblocks = (npts >= 32) ? std::min(npts, FIXED_BLOCKS) : 1;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    const bool parallel_blocks = (nblocks > 1) && (max_threads > 1);
    std::vector<double> block_res;
    std::vector<std::vector<double>> block_dres;
    std::vector<std::vector<double>> block_d2res;
    if (parallel_blocks) {
        block_res.assign(nblocks, 0.0);
        MYIF(deriv > 0) {
            block_dres.resize(nblocks);
        }
        MYIF(deriv > 1) {
            block_d2res.resize(nblocks);
        }
    }

#pragma omp parallel if(parallel_blocks)
    {
        AlignedPaddedVec drtilij0, drtilij1, drtilij2;
        AlignedPaddedVec dresij0, dresij1, dresij2;
        AlignedPaddedVec dw_ij;
        AlignedPaddedVec dtang_ij0, dtang_ij1, dtang_ij2;
        AlignedPaddedVec dB2_ij, dBij0, dBij1, dBij2, dmodB_ij;
        MYIF(deriv > 1) {
            drtilij0 = AlignedPaddedVec(dim, 0);
            drtilij1 = AlignedPaddedVec(dim, 0);
            drtilij2 = AlignedPaddedVec(dim, 0);
            dresij0 = AlignedPaddedVec(dim, 0);
            dresij1 = AlignedPaddedVec(dim, 0);
            dresij2 = AlignedPaddedVec(dim, 0);
            dw_ij = AlignedPaddedVec(dim, 0);
            dtang_ij0 = AlignedPaddedVec(dim, 0);
            dtang_ij1 = AlignedPaddedVec(dim, 0);
            dtang_ij2 = AlignedPaddedVec(dim, 0);
            dB2_ij = AlignedPaddedVec(dim, 0);
            dBij0 = AlignedPaddedVec(dim, 0);
            dBij1 = AlignedPaddedVec(dim, 0);
            dBij2 = AlignedPaddedVec(dim, 0);
            dmodB_ij = AlignedPaddedVec(dim, 0);
        }

        std::vector<double> reused_dres;
        std::vector<double> reused_d2res;
        if (!parallel_blocks) {
            MYIF(deriv > 0) {
                reused_dres.assign(dim, 0.0);
            }
            MYIF(deriv > 1) {
                reused_d2res.assign(dim * dim, 0.0);
            }
        }

#pragma omp for schedule(static)
        for (int b = 0; b < nblocks; ++b) {
            const int idx_begin = static_cast<int>((static_cast<long long>(npts) * b) / nblocks);
            const int idx_end = static_cast<int>((static_cast<long long>(npts) * (b + 1)) / nblocks);

            double local_res = 0.0;
            std::vector<double> owned_dres;
            std::vector<double> owned_d2res;
            if (parallel_blocks) {
                MYIF(deriv > 0) {
                    owned_dres.assign(dim, 0.0);
                }
                MYIF(deriv > 1) {
                    owned_d2res.assign(dim * dim, 0.0);
                }
            } else {
                MYIF(deriv > 0) {
                    std::fill(reused_dres.begin(), reused_dres.end(), 0.0);
                }
                MYIF(deriv > 1) {
                    std::fill(reused_d2res.begin(), reused_d2res.end(), 0.0);
                }
            }
            std::vector<double>& local_dres = parallel_blocks ? owned_dres : reused_dres;
            std::vector<double>& local_d2res = parallel_blocks ? owned_d2res : reused_d2res;

            for (int idx = idx_begin; idx < idx_end; ++idx) {
                int i = idx / ntheta;
                int j = idx % ntheta;

                double B0 = B(i, j, 0);
                double B1 = B(i, j, 1);
                double B2_c = B(i, j, 2);
                double B2ij = B0*B0 + B1*B1 + B2_c*B2_c;
                double rB2ij = 1.0 / B2ij;
                double wij = weight_inv_modB ? sqrt(rB2ij) : 1.0;
                double modB_ij = sqrt(B2ij);
                double powrmodBijthree = wij*wij*wij;

                double xtheta0 = xtheta(i, j, 0);
                double xtheta1 = xtheta(i, j, 1);
                double xtheta2 = xtheta(i, j, 2);
                double tang_ij0 = xphi(i, j, 0) + iota * xtheta0;
                double tang_ij1 = xphi(i, j, 1) + iota * xtheta1;
                double tang_ij2 = xphi(i, j, 2) + iota * xtheta2;

                double resij0 = G * B0 - B2ij * tang_ij0;
                double resij1 = G * B1 - B2ij * tang_ij1;
                double resij2 = G * B2_c - B2ij * tang_ij2;

                double rtil_ij0 = resij0 * wij;
                double rtil_ij1 = resij1 * wij;
                double rtil_ij2 = resij2 * wij;

                local_res += 0.5 * (rtil_ij0*rtil_ij0 + rtil_ij1*rtil_ij1 + rtil_ij2*rtil_ij2);

                MYIF(deriv > 0) {
                    double dB00 = dB_dx(i, j, 0, 0), dB10 = dB_dx(i, j, 1, 0), dB20 = dB_dx(i, j, 2, 0);
                    double dB01 = dB_dx(i, j, 0, 1), dB11 = dB_dx(i, j, 1, 1), dB21 = dB_dx(i, j, 2, 1);
                    double dB02 = dB_dx(i, j, 0, 2), dB12 = dB_dx(i, j, 1, 2), dB22 = dB_dx(i, j, 2, 2);

                    for (size_t m = 0; m < ndofs; ++m) {
                        double dx0m = dx_ds(i, j, 0, m);
                        double dx1m = dx_ds(i, j, 1, m);
                        double dx2m = dx_ds(i, j, 2, m);
                        double dBij0m = dB00 * dx0m + dB10 * dx1m + dB20 * dx2m;
                        double dBij1m = dB01 * dx0m + dB11 * dx1m + dB21 * dx2m;
                        double dBij2m = dB02 * dx0m + dB12 * dx1m + dB22 * dx2m;

                        double dB2_ijm = 2.0 * (B0 * dBij0m + B1 * dBij1m + B2_c * dBij2m);
                        double tang_ij0m = iota * dxtheta_ds(i, j, 0, m) + dxphi_ds(i, j, 0, m);
                        double tang_ij1m = iota * dxtheta_ds(i, j, 1, m) + dxphi_ds(i, j, 1, m);
                        double tang_ij2m = iota * dxtheta_ds(i, j, 2, m) + dxphi_ds(i, j, 2, m);

                        double dresij0m = G * dBij0m - (dB2_ijm * tang_ij0 + B2ij * tang_ij0m);
                        double dresij1m = G * dBij1m - (dB2_ijm * tang_ij1 + B2ij * tang_ij1m);
                        double dresij2m = G * dBij2m - (dB2_ijm * tang_ij2 + B2ij * tang_ij2m);

                        double dmodB_ijm = 0.5 * dB2_ijm * wij;
                        double dw_ijm = weight_inv_modB ? -dmodB_ijm * rB2ij : 0.0;
                        double drtil_ij0m = dresij0m * wij + dw_ijm * resij0;
                        double drtil_ij1m = dresij1m * wij + dw_ijm * resij1;
                        double drtil_ij2m = dresij2m * wij + dw_ijm * resij2;

                        local_dres[m] += rtil_ij0 * drtil_ij0m + rtil_ij1 * drtil_ij1m + rtil_ij2 * drtil_ij2m;

                        MYIF(deriv > 1) {
                            drtilij0[m] = drtil_ij0m;
                            drtilij1[m] = drtil_ij1m;
                            drtilij2[m] = drtil_ij2m;
                            dB2_ij[m] = dB2_ijm;
                            dtang_ij0[m] = tang_ij0m;
                            dtang_ij1[m] = tang_ij1m;
                            dtang_ij2[m] = tang_ij2m;
                            dresij0[m] = dresij0m;
                            dresij1[m] = dresij1m;
                            dresij2[m] = dresij2m;
                            dBij0[m] = dBij0m;
                            dBij1[m] = dBij1m;
                            dBij2[m] = dBij2m;
                            dw_ij[m] = dw_ijm;
                            dmodB_ij[m] = dmodB_ijm;
                        }
                    }

                    double dres_ij0iota = -B2ij * xtheta0;
                    double dres_ij1iota = -B2ij * xtheta1;
                    double dres_ij2iota = -B2ij * xtheta2;

                    double drtil_ij0iota = dres_ij0iota * wij;
                    double drtil_ij1iota = dres_ij1iota * wij;
                    double drtil_ij2iota = dres_ij2iota * wij;
                    local_dres[ndofs + 0] += rtil_ij0 * drtil_ij0iota + rtil_ij1 * drtil_ij1iota + rtil_ij2 * drtil_ij2iota;

                    double dres_ij0_dG = B0;
                    double dres_ij1_dG = B1;
                    double dres_ij2_dG = B2_c;

                    double drtil_ij0_dG = wij * dres_ij0_dG;
                    double drtil_ij1_dG = wij * dres_ij1_dG;
                    double drtil_ij2_dG = wij * dres_ij2_dG;
                    local_dres[ndofs + 1] += rtil_ij0 * drtil_ij0_dG + rtil_ij1 * drtil_ij1_dG + rtil_ij2 * drtil_ij2_dG;

                    MYIF(deriv > 1) {
                        drtilij0[ndofs + 0] = drtil_ij0iota;
                        drtilij1[ndofs + 0] = drtil_ij1iota;
                        drtilij2[ndofs + 0] = drtil_ij2iota;
                        drtilij0[ndofs + 1] = drtil_ij0_dG;
                        drtilij1[ndofs + 1] = drtil_ij1_dG;
                        drtilij2[ndofs + 1] = drtil_ij2_dG;

                        for (size_t m = 0; m < dim; ++m) {
                            for (size_t n = m; n < dim; ++n) {
                                local_d2res[m * dim + n] += drtilij0[m] * drtilij0[n] + drtilij1[m] * drtilij1[n] + drtilij2[m] * drtilij2[n];
                            }
                        }

                        double H000 = d2B_dx2(i, j, 0, 0, 0), H001 = d2B_dx2(i, j, 0, 0, 1), H002 = d2B_dx2(i, j, 0, 0, 2);
                        double H100 = d2B_dx2(i, j, 1, 0, 0), H101 = d2B_dx2(i, j, 1, 0, 1), H102 = d2B_dx2(i, j, 1, 0, 2);
                        double H200 = d2B_dx2(i, j, 2, 0, 0), H201 = d2B_dx2(i, j, 2, 0, 1), H202 = d2B_dx2(i, j, 2, 0, 2);

                        double H010 = d2B_dx2(i, j, 0, 1, 0), H011 = d2B_dx2(i, j, 0, 1, 1), H012 = d2B_dx2(i, j, 0, 1, 2);
                        double H110 = d2B_dx2(i, j, 1, 1, 0), H111 = d2B_dx2(i, j, 1, 1, 1), H112 = d2B_dx2(i, j, 1, 1, 2);
                        double H210 = d2B_dx2(i, j, 2, 1, 0), H211 = d2B_dx2(i, j, 2, 1, 1), H212 = d2B_dx2(i, j, 2, 1, 2);

                        double H020 = d2B_dx2(i, j, 0, 2, 0), H021 = d2B_dx2(i, j, 0, 2, 1), H022 = d2B_dx2(i, j, 0, 2, 2);
                        double H120 = d2B_dx2(i, j, 1, 2, 0), H121 = d2B_dx2(i, j, 1, 2, 1), H122 = d2B_dx2(i, j, 1, 2, 2);
                        double H220 = d2B_dx2(i, j, 2, 2, 0), H221 = d2B_dx2(i, j, 2, 2, 1), H222 = d2B_dx2(i, j, 2, 2, 2);

                        for (size_t m = 0; m < ndofs; ++m) {
                            double dx0m = dx_ds(i, j, 0, m), dx1m = dx_ds(i, j, 1, m), dx2m = dx_ds(i, j, 2, m);
                            double M00 = H000 * dx0m + H100 * dx1m + H200 * dx2m;
                            double M01 = H001 * dx0m + H101 * dx1m + H201 * dx2m;
                            double M02 = H002 * dx0m + H102 * dx1m + H202 * dx2m;

                            double M10 = H010 * dx0m + H110 * dx1m + H210 * dx2m;
                            double M11 = H011 * dx0m + H111 * dx1m + H211 * dx2m;
                            double M12 = H012 * dx0m + H112 * dx1m + H212 * dx2m;

                            double M20 = H020 * dx0m + H120 * dx1m + H220 * dx2m;
                            double M21 = H021 * dx0m + H121 * dx1m + H221 * dx2m;
                            double M22 = H022 * dx0m + H122 * dx1m + H222 * dx2m;

                            for (size_t n = m; n < ndofs; ++n) {
                                double dxn0 = dx_ds(i, j, 0, n), dxn1 = dx_ds(i, j, 1, n), dxn2 = dx_ds(i, j, 2, n);
                                double d2Bij0_mn = M00 * dxn0 + M10 * dxn1 + M20 * dxn2;
                                double d2Bij1_mn = M01 * dxn0 + M11 * dxn1 + M21 * dxn2;
                                double d2Bij2_mn = M02 * dxn0 + M12 * dxn1 + M22 * dxn2;

                                double d2B2_ijmn = 2.0 * (dBij0[m] * dBij0[n] + dBij1[m] * dBij1[n] + dBij2[m] * dBij2[n]
                                    + B0 * d2Bij0_mn + B1 * d2Bij1_mn + B2_c * d2Bij2_mn);
                                double term1_0 = -dtang_ij0[n] * dB2_ij[m];
                                double term1_1 = -dtang_ij1[n] * dB2_ij[m];
                                double term1_2 = -dtang_ij2[n] * dB2_ij[m];

                                double term2_0 = -dtang_ij0[m] * dB2_ij[n];
                                double term2_1 = -dtang_ij1[m] * dB2_ij[n];
                                double term2_2 = -dtang_ij2[m] * dB2_ij[n];

                                double term3_0 = -tang_ij0 * d2B2_ijmn;
                                double term3_1 = -tang_ij1 * d2B2_ijmn;
                                double term3_2 = -tang_ij2 * d2B2_ijmn;

                                double d2res_ij0mn = G * d2Bij0_mn + term1_0 + term2_0 + term3_0;
                                double d2res_ij1mn = G * d2Bij1_mn + term1_1 + term2_1 + term3_1;
                                double d2res_ij2mn = G * d2Bij2_mn + term1_2 + term2_2 + term3_2;

                                double d2modB_ijmn = (2.0 * B2ij * d2B2_ijmn - dB2_ij[m] * dB2_ij[n]) * powrmodBijthree / 4.0;
                                double d2wij_mn = weight_inv_modB ? (2.0 * dmodB_ij[m] * dmodB_ij[n] - modB_ij * d2modB_ijmn) * powrmodBijthree : 0.0;

                                double d2rtil_0mn = dresij0[m] * dw_ij[n] + dresij0[n] * dw_ij[m] + d2res_ij0mn * wij + resij0 * d2wij_mn;
                                double d2rtil_1mn = dresij1[m] * dw_ij[n] + dresij1[n] * dw_ij[m] + d2res_ij1mn * wij + resij1 * d2wij_mn;
                                double d2rtil_2mn = dresij2[m] * dw_ij[n] + dresij2[n] * dw_ij[m] + d2res_ij2mn * wij + resij2 * d2wij_mn;

                                local_d2res[m * dim + n] += rtil_ij0 * d2rtil_0mn + rtil_ij1 * d2rtil_1mn + rtil_ij2 * d2rtil_2mn;
                            }

                            double d2res_ij0miota = -(dB2_ij[m] * xtheta0 + B2ij * dxtheta_ds(i, j, 0, m));
                            double d2res_ij1miota = -(dB2_ij[m] * xtheta1 + B2ij * dxtheta_ds(i, j, 1, m));
                            double d2res_ij2miota = -(dB2_ij[m] * xtheta2 + B2ij * dxtheta_ds(i, j, 2, m));

                            double d2rtil_ij0miota = d2res_ij0miota * wij + dres_ij0iota * dw_ij[m];
                            double d2rtil_ij1miota = d2res_ij1miota * wij + dres_ij1iota * dw_ij[m];
                            double d2rtil_ij2miota = d2res_ij2miota * wij + dres_ij2iota * dw_ij[m];
                            local_d2res[m * dim + ndofs] += rtil_ij0 * d2rtil_ij0miota + rtil_ij1 * d2rtil_ij1miota + rtil_ij2 * d2rtil_ij2miota;

                            double d2rtil_ij0mG = dBij0[m] * wij + dres_ij0_dG * dw_ij[m];
                            double d2rtil_ij1mG = dBij1[m] * wij + dres_ij1_dG * dw_ij[m];
                            double d2rtil_ij2mG = dBij2[m] * wij + dres_ij2_dG * dw_ij[m];
                            local_d2res[m * dim + ndofs + 1] += rtil_ij0 * d2rtil_ij0mG + rtil_ij1 * d2rtil_ij1mG + rtil_ij2 * d2rtil_ij2mG;
                        }
                    }
                }
            }

            if (parallel_blocks) {
                block_res[b] = local_res;
                MYIF(deriv > 0) {
                    block_dres[b] = std::move(owned_dres);
                }
                MYIF(deriv > 1) {
                    block_d2res[b] = std::move(owned_d2res);
                }
            } else {
                res += local_res;
                MYIF(deriv > 0) {
                    for (size_t m = 0; m < dim; ++m) {
                        dres(m) += local_dres[m];
                    }
                }
                MYIF(deriv > 1) {
                    for (size_t m = 0; m < dim; ++m) {
                        const size_t row_off = m * dim;
                        for (size_t n = m; n < dim; ++n) {
                            d2res(m, n) += local_d2res[row_off + n];
                        }
                    }
                }
            }
        }
    }

    // Add the block sums in block order. The blocks do not depend on the number of
    // threads, so neither does the result.
    if (parallel_blocks) {
        for (int b = 0; b < nblocks; ++b) {
            res += block_res[b];
        }
        MYIF(deriv > 0) {
            for (int b = 0; b < nblocks; ++b) {
                const auto& bd = block_dres[b];
                for (size_t m = 0; m < dim; ++m) {
                    dres(m) += bd[m];
                }
            }
        }
        MYIF(deriv > 1) {
            for (int b = 0; b < nblocks; ++b) {
                const auto& bh = block_d2res[b];
                for (size_t m = 0; m < dim; ++m) {
                    const size_t row_off = m * dim;
                    for (size_t n = m; n < dim; ++n) {
                        d2res(m, n) += bh[row_off + n];
                    }
                }
            }
        }
    }
    MYIF(deriv > 1) {
        // symmetrize the Hessian
        for (size_t m = 0; m < dim; ++m) {
            for (size_t n = m + 1; n < dim; ++n) {
                d2res(n, m) = d2res(m, n);
            }
        }
    }
}

#endif
