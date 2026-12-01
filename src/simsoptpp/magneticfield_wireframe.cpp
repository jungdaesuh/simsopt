#include "magneticfield_wireframe.h"
#include "wireframe_field_impl.h"
#include <fmt/core.h>
#include <fmt/format.h>
#include <xtensor/containers/xarray.hpp>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

template<template<class, std::size_t, xt::layout_type> class T, class Array, class IntArray>
WireframeField<T, Array, IntArray>::WireframeField(
        const vector<Array>& _nodes, const IntArray& _segments,
        const vector<double>& _seg_signs, const Array& _currents)
    : nodes(_nodes), segments(_segments), seg_signs(_seg_signs), currents(_currents) {
    validate_inputs();
}

template<template<class, std::size_t, xt::layout_type> class T, class Array, class IntArray>
void WireframeField<T, Array, IntArray>::validate_inputs() const {
    if (segments.dimension() != 2 || segments.shape(1) != 2 || segments.shape(0) == 0)
        throw std::invalid_argument("segments must have shape (n_segments, 2) with n_segments > 0");
    using Index = typename IntArray::value_type;
    if constexpr (!std::is_integral_v<Index> || std::is_same_v<Index, bool>)
        throw std::invalid_argument("segments must hold non-negative int32 node indices");
    if (nodes.empty() || seg_signs.size() != nodes.size())
        throw std::invalid_argument("nodes must be nonempty with one seg_signs entry per half-period");

    std::size_t min_nodes = std::numeric_limits<std::size_t>::max();
    for (const auto& period_nodes : nodes) {
        if (period_nodes.dimension() != 2 || period_nodes.shape(1) != 3 || period_nodes.shape(0) == 0)
            throw std::invalid_argument("each nodes array must have shape (n_nodes, 3) with n_nodes > 0");
        min_nodes = std::min(min_nodes, period_nodes.shape(0));
    }
    for (const auto index : segments) {
        if (index < 0 || index > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("segments must hold non-negative int32 node indices");
        if (static_cast<std::size_t>(index) >= min_nodes)
            throw std::invalid_argument("segments node indices must be in bounds in every half-period");
    }
    if (currents.dimension() != 1 || currents.size() != segments.shape(0))
        throw std::invalid_argument("currents must be one-dimensional with one current per segment");
}

template<class Array>
void set_array_to_zero(Array& data){
    std::fill(data.begin(), data.end(), 0.);
}


template<template<class, std::size_t, xt::layout_type> class T, class Array, class IntArray>
void WireframeField<T, Array, IntArray>::compute(int derivatives) {
    // Native callers can edit the field arrays after construction.
    validate_inputs();

    auto points = this->get_points_cart_ref();
    this->fill_points(points);
    Array dummyjac = xt::zeros<double>({1, 1, 1});
    Array dummyhess = xt::zeros<double>({1, 1, 1, 1});
    Tensor3 _dummyjac = xt::zeros<double>({1, 1, 1});
    Tensor4 _dummyhess = xt::zeros<double>({1, 1, 1, 1});

    const std::size_t nHalfPrds = this->nodes.size();
    const std::size_t nSegments = this->segments.shape(0);
    std::vector<double> node0 (3, 0.);
    std::vector<double> node1 (3, 0.);

    Tensor2& B = data_B.get_or_create({npoints, 3});
    Tensor3& dB = derivatives >= 1 ? data_dB.get_or_create({npoints, 3, 3}) : _dummyjac;
    Tensor4& ddB = derivatives >= 2 ? data_ddB.get_or_create({npoints, 3, 3, 3}) : _dummyhess;

    set_array_to_zero(B);
    set_array_to_zero(dB);
    set_array_to_zero(ddB);

    // Creating new xtensor arrays from an openmp thread doesn't appear
    // to be safe. so we do that here in serial.
    for (std::size_t i = 0; i < nSegments; ++i) {
        field_cache.get_or_create(fmt::format("B_{}", i), {npoints, 3});
        if(derivatives > 0)
            field_cache.get_or_create(fmt::format("dB_{}", i), {npoints, 3, 3});
        if(derivatives > 1)
            field_cache.get_or_create(fmt::format("ddB_{}", i), {npoints, 3, 3, 3});
    }

    Array Bij = xt::zeros<double>({npoints, 3});
    Array dBij = xt::zeros<double>({npoints, 3, 3});
    Array ddBij = xt::zeros<double>({npoints, 3, 3, 3});

    // The loop below appears to not be thread safe. Running serially for now.
    //#pragma omp parallel for
    for (std::size_t i = 0; i < nSegments; ++i) {

        Array& Bi = field_cache.get_or_create(fmt::format("B_{}", i), 
                                              {npoints, 3});
        set_array_to_zero(Bi);

        if (derivatives > 0) {
            Array& dBi = field_cache.get_or_create(fmt::format("dB_{}", i),
                                                   {npoints, 3, 3});
            set_array_to_zero(dBi);
        }

        const auto ind0 = segments(i, 0);
        const auto ind1 = segments(i, 1);

        for (std::size_t j = 0; j < nHalfPrds; ++j) {
            const auto& period_nodes = nodes[j];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                node0[axis] = period_nodes(ind0, axis);
                node1[axis] = period_nodes(ind1, axis);
            }

            if(derivatives == 0){
                wireframe_field_kernel<Array, 0>(pointsx, pointsy, pointsz, 
                    node0, node1, Bij, dummyjac, dummyhess);
                Bi += seg_signs[j] * Bij;

            } else {
    
                if(derivatives == 1) {
                    Array& dBi = field_cache.get_or_create(
                                     fmt::format("dB_{}", i), {npoints, 3, 3});
                    wireframe_field_kernel<Array, 1>(pointsx, pointsy, pointsz, 
                        node0, node1, Bij, dBij, dummyhess);
                    Bi += seg_signs[j] * Bij;
                    dBi += seg_signs[j] * dBij;

                } else {
    
                    throw logic_error("Second spatial derivatives not "
                                      "implemented for WireframeField");

                }
    
            }
        }
    }
    for (std::size_t i = 0; i < nSegments; ++i) {
        Array& Bi = field_cache.get_or_create(fmt::format("B_{}", i), {npoints, 3});
        double current = currents(i);
        xt::noalias(B) = B + current * Bi;
    }
    if(derivatives>=1) {
        for (std::size_t i = 0; i < nSegments; ++i) {
            Array& dBi = field_cache.get_or_create(fmt::format("dB_{}", i), {npoints, 3, 3});
            double current = currents(i);
            xt::noalias(dB) = dB + current * dBi;
        }
    }
    if(derivatives>=2) {
        for (std::size_t i = 0; i < nSegments; ++i) {
            Array& ddBi = field_cache.get_or_create(fmt::format("ddB_{}", i), {npoints, 3, 3, 3});
            double current = currents(i);
            xt::noalias(ddB) = ddB + current * ddBi;
        }
    }
}


#include "xtensor-python/pyarray.hpp"     // Numpy bindings
#include "xtensor-python/pytensor.hpp"     // Numpy bindings
typedef xt::pyarray<double> PyArray;
typedef xt::pyarray<int> PyIntArray;
template class WireframeField<xt::pytensor, PyArray, PyIntArray>;
