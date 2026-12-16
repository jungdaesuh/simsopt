#include "magneticfield_biotsavart.h"
#include "biot_savart_impl.h"
#include <algorithm>
#include <vector>
#include <fmt/core.h>
#include <fmt/format.h>
#ifdef _OPENMP
#include <omp.h>
#endif

template<class Array>
void set_array_to_zero(Array& data){
    std::fill(data.begin(), data.end(), 0.);
}

// Sums I_i B_i, and the requested derivatives, over the coils. The points are split into
// disjoint ranges of whole SIMD batches, one per thread, and every thread adds the coils in
// the fixed order 0, ..., ncoils-1 on its own points, so the sums do not depend on the
// number of threads. Bi[i], dBi[i] and ddBi[i] receive the field of coil i on the points.
template<class Array, class TB, class TdB, class TddB>
void sum_coil_fields(int derivatives, int npoints,
        AlignedPaddedVec& pointsx, AlignedPaddedVec& pointsy, AlignedPaddedVec& pointsz,
        const std::vector<Array*>& gammas, const std::vector<Array*>& gammadashes, const std::vector<double>& currents,
        const std::vector<Array*>& Bi, const std::vector<Array*>& dBi, const std::vector<Array*>& ddBi,
        TB& B, TdB& dB, TddB& ddB) {
    const int ncoils = static_cast<int>(currents.size());
#if defined(USE_XSIMD)
    constexpr long long batch = xsimd::simd_type<double>::size;
#else
    constexpr long long batch = 1;
#endif
    const long long nbatches = (static_cast<long long>(npoints) + batch - 1) / batch;

#pragma omp parallel if(npoints >= 64)
    {
        int tid = 0;
        int nthreads = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthreads = omp_get_num_threads();
#endif
        const int p_begin = static_cast<int>(std::min((nbatches * tid / nthreads) * batch, static_cast<long long>(npoints)));
        const int p_end = static_cast<int>(std::min((nbatches * (tid + 1) / nthreads) * batch, static_cast<long long>(npoints)));
        for (int i = 0; i < ncoils && p_begin < p_end; ++i) {
            Array& gamma = *gammas[i];
            Array& gammadash = *gammadashes[i];
            Array& B_i = *Bi[i];
            Array& dB_i = *dBi[i];
            Array& ddB_i = *ddBi[i];
            const double current = currents[i];
            if (derivatives == 0) {
                biot_savart_kernel_range<Array, 0>(pointsx, pointsy, pointsz, gamma, gammadash, B_i, dB_i, ddB_i, p_begin, p_end);
            } else if (derivatives == 1) {
                biot_savart_kernel_range<Array, 1>(pointsx, pointsy, pointsz, gamma, gammadash, B_i, dB_i, ddB_i, p_begin, p_end);
            } else {
                biot_savart_kernel_range<Array, 2>(pointsx, pointsy, pointsz, gamma, gammadash, B_i, dB_i, ddB_i, p_begin, p_end);
            }
            for (int p = p_begin; p < p_end; ++p) {
                for (int k = 0; k < 3; ++k) {
                    B(p, k) += current * B_i(p, k);
                }
                if (derivatives >= 1) {
                    for (int k1 = 0; k1 < 3; ++k1) {
                        for (int k = 0; k < 3; ++k) {
                            dB(p, k1, k) += current * dB_i(p, k1, k);
                        }
                    }
                }
                if (derivatives >= 2) {
                    for (int k1 = 0; k1 < 3; ++k1) {
                        for (int k2 = 0; k2 < 3; ++k2) {
                            for (int k = 0; k < 3; ++k) {
                                ddB(p, k1, k2, k) += current * ddB_i(p, k1, k2, k);
                            }
                        }
                    }
                }
            }
        }
    }
}


template<template<class, std::size_t, xt::layout_type> class T, class Array>
void BiotSavart<T, Array>::compute(int derivatives) {
    if (derivatives < 0 || derivatives > 2) {
        throw logic_error("Only two derivatives of Biot Savart implemented");
    }
    auto points = this->get_points_cart_ref();
    this->fill_points(points);
    Array dummyjac = xt::zeros<double>({1, 1, 1});
    Array dummyhess = xt::zeros<double>({1, 1, 1, 1});
    Tensor3 _dummyjac = xt::zeros<double>({1, 1, 1});
    Tensor4 _dummyhess = xt::zeros<double>({1, 1, 1, 1});
    int ncoils = this->coils.size();
    Tensor2& B = data_B.get_or_create({npoints, 3});
    Tensor3& dB = derivatives >= 1 ? data_dB.get_or_create({npoints, 3, 3}) : _dummyjac;
    Tensor4& ddB = derivatives >= 2 ? data_ddB.get_or_create({npoints, 3, 3, 3}) : _dummyhess;

    set_array_to_zero(B);
    set_array_to_zero(dB);
    set_array_to_zero(ddB);

    // Creating xtensor arrays and reading the Python-backed currents from an
    // OpenMP thread is not safe, so everything is prepared here in serial.
    std::vector<double> currents(ncoils, 0.);
    std::vector<Array*> gammas(ncoils), gammadashes(ncoils);
    std::vector<Array*> Bi(ncoils), dBi(ncoils, &dummyjac), ddBi(ncoils, &dummyhess);
    for (int i = 0; i < ncoils; ++i) {
        gammas[i] = &this->coils[i]->curve->gamma();
        gammadashes[i] = &this->coils[i]->curve->gammadash();
        Bi[i] = &field_cache.get_or_create(fmt::format("B_{}", i), {npoints, 3});
        if(derivatives > 0)
            dBi[i] = &field_cache.get_or_create(fmt::format("dB_{}", i), {npoints, 3, 3});
        if(derivatives > 1)
            ddBi[i] = &field_cache.get_or_create(fmt::format("ddB_{}", i), {npoints, 3, 3, 3});
        currents[i] = this->coils[i]->current->get_value();
    }
    if (npoints == 0 || ncoils == 0) {
        return;
    }
    sum_coil_fields<Array>(derivatives, npoints, pointsx, pointsy, pointsz, gammas, gammadashes, currents, Bi, dBi, ddBi, B, dB, ddB);
}


// Total field B = sum_i I_i B_i and its spatial derivatives, without storing the
// per-coil fields B_i in the field cache. The per-coil fields are only needed for
// derivatives with respect to the coil currents, and compute() fills them on demand.
template<template<class, std::size_t, xt::layout_type> class T, class Array>
void BiotSavart<T, Array>::compute_total_only(int derivatives) {
    if (derivatives < 0 || derivatives > 2) {
        throw logic_error("Only two derivatives of Biot Savart implemented");
    }
    auto points = this->get_points_cart_ref();
    this->fill_points(points);
    int ncoils = this->coils.size();
    Tensor3 _dummyjac = xt::zeros<double>({1, 1, 1});
    Tensor4 _dummyhess = xt::zeros<double>({1, 1, 1, 1});
    Tensor2& B = data_B.get_or_create({npoints, 3});
    Tensor3& dB = derivatives >= 1 ? data_dB.get_or_create({npoints, 3, 3}) : _dummyjac;
    Tensor4& ddB = derivatives >= 2 ? data_ddB.get_or_create({npoints, 3, 3, 3}) : _dummyhess;
    set_array_to_zero(B);
    set_array_to_zero(dB);
    set_array_to_zero(ddB);

    std::vector<double> currents(ncoils, 0.);
    std::vector<Array*> gammas(ncoils), gammadashes(ncoils);
    for (int i = 0; i < ncoils; ++i) {
        gammas[i] = &this->coils[i]->curve->gamma();
        gammadashes[i] = &this->coils[i]->curve->gammadash();
        currents[i] = this->coils[i]->current->get_value();
    }
    if (npoints == 0 || ncoils == 0) {
        return;
    }

    // One scratch field shared by all coils: each thread overwrites only its own points
    // before adding them, so the coils can reuse it one after another.
    Array Bi = xt::zeros<double>({npoints, 3});
    Array dBi = derivatives >= 1 ? Array(xt::zeros<double>({npoints, 3, 3})) : Array(xt::zeros<double>({1, 1, 1}));
    Array ddBi = derivatives >= 2 ? Array(xt::zeros<double>({npoints, 3, 3, 3})) : Array(xt::zeros<double>({1, 1, 1, 1}));
    sum_coil_fields<Array>(derivatives, npoints, pointsx, pointsy, pointsz, gammas, gammadashes, currents,
            std::vector<Array*>(ncoils, &Bi), std::vector<Array*>(ncoils, &dBi), std::vector<Array*>(ncoils, &ddBi), B, dB, ddB);
}

template<template<class, std::size_t, xt::layout_type> class T, class Array>
void BiotSavart<T, Array>::compute_A(int derivatives) {
    //fmt::print("Calling compute({})\n", derivatives);
    auto points = this->get_points_cart_ref();
    this->fill_points(points);
    Array dummyjac = xt::zeros<double>({1, 1, 1});
    Array dummyhess = xt::zeros<double>({1, 1, 1, 1});
    Tensor3 _dummyjac = xt::zeros<double>({1, 1, 1});
    Tensor4 _dummyhess = xt::zeros<double>({1, 1, 1, 1});
    int ncoils = this->coils.size();
    Tensor2& A = data_A.get_or_create({npoints, 3});
    Tensor3& dA = derivatives >= 1 ? data_dA.get_or_create({npoints, 3, 3}) : _dummyjac;
    Tensor4& ddA = derivatives >= 2 ? data_ddA.get_or_create({npoints, 3, 3, 3}) : _dummyhess;

    set_array_to_zero(A);
    set_array_to_zero(dA);
    set_array_to_zero(ddA);

    // Creating new xtensor arrays from an openmp thread doesn't appear
    // to be safe. so we do that here in serial.
    // We also acquire all currents here. The reason for that is that some
    // coils point at the same current in the background, and if the
    // `get_value` function for that is implemented in python, then this will
    // freeze in parallel.
    std::vector<double> currents(ncoils, 0.);
    for (int i = 0; i < ncoils; ++i) {
        this->coils[i]->curve->gamma();
        this->coils[i]->curve->gammadash();
        field_cache.get_or_create(fmt::format("A_{}", i), {npoints, 3});
        if(derivatives > 0)
            field_cache.get_or_create(fmt::format("dA_{}", i), {npoints, 3, 3});
        if(derivatives > 1)
            field_cache.get_or_create(fmt::format("ddA_{}", i), {npoints, 3, 3, 3});
        currents[i] = this->coils[i]->current->get_value();
    }

#pragma omp parallel for
    for (int i = 0; i < ncoils; ++i) {
        Array& Ai = field_cache.get_or_create(fmt::format("A_{}", i), {npoints, 3});
        set_array_to_zero(Ai);
        Array& gamma = this->coils[i]->curve->gamma();
        Array& gammadash = this->coils[i]->curve->gammadash();
        double current = currents[i];
        if(derivatives == 0){
            biot_savart_kernel_A<Array, 0>(pointsx, pointsy, pointsz, gamma, gammadash, Ai, dummyjac, dummyhess);
        } else {
            Array& dAi = field_cache.get_or_create(fmt::format("dA_{}", i), {npoints, 3, 3});
            set_array_to_zero(dAi);
            if(derivatives == 1) {
                biot_savart_kernel_A<Array, 1>(pointsx, pointsy, pointsz, gamma, gammadash, Ai, dAi, dummyhess);
            } else {
                Array& ddAi = field_cache.get_or_create(fmt::format("ddA_{}", i), {npoints, 3, 3, 3});
                set_array_to_zero(ddAi);
                if (derivatives == 2) {
                    biot_savart_kernel_A<Array, 2>(pointsx, pointsy, pointsz, gamma, gammadash, Ai, dAi, ddAi);
                } else {
                    throw logic_error("Only two derivatives of Biot Savart vector potential implemented");
                }
            }
        }
    }
    for (int i = 0; i < ncoils; ++i) {
        Array& Ai = field_cache.get_or_create(fmt::format("A_{}", i), {npoints, 3});
        double current = this->coils[i]->current->get_value();
        xt::noalias(A) = A + current * Ai;
    }
    if(derivatives>=1) {
        for (int i = 0; i < ncoils; ++i) {
            Array& dAi = field_cache.get_or_create(fmt::format("dA_{}", i), {npoints, 3, 3});
            double current = this->coils[i]->current->get_value();
            xt::noalias(dA) = dA + current * dAi;
        }
    }
    if(derivatives>=2) {
        for (int i = 0; i < ncoils; ++i) {
            Array& ddAi = field_cache.get_or_create(fmt::format("ddA_{}", i), {npoints, 3, 3, 3});
            double current = this->coils[i]->current->get_value();
            xt::noalias(ddA) = ddA + current * ddAi;
        }
    }
}


#include "xtensor-python/pyarray.hpp"     // Numpy bindings
#include "xtensor-python/pytensor.hpp"     // Numpy bindings
typedef xt::pyarray<double> PyArray;
template class BiotSavart<xt::pytensor, PyArray>;
