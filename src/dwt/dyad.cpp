// toolboxes/wavelet/src/dwt/dyad.cpp
//
// Dyadic upsample/downsample helpers and wmaxlev.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/utf8.h>
#include <stem/wavelet.h>
#include <numkit/wavelet/dwt/dyad.hpp>
#include <numkit/wavelet/filter/wfilters.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::wavelet {

namespace {

char dyad_argcheck(const Value & /*x*/, keel::i32 /*odd*/, char type)
{
    const char c = keel::to_ascii_lower(type);
    if (c != 'c' && c != 'r' && c != 'm')
        throw Error("dyad: type must be 'c', 'r', or 'm'",
                    0, 0, "dyad", "", "numkit:dyad:type");
    return c;
}

stem::wavelet::DyadAxis mapDyadAxis(char type) noexcept
{
    if (type == 'c') return stem::wavelet::DyadAxis::Cols;
    if (type == 'r') return stem::wavelet::DyadAxis::Rows;
    return stem::wavelet::DyadAxis::Both;
}

void wmaxlev_argcheck(const Value &N, keel::StringRef /*wname*/)
{
    if (N.numel() == 0)
        throw Error("wmaxlev: N must not be empty",
                    0, 0, "wmaxlev", "", "numkit:wmaxlev:empty");
}

void readShape(const Value &x, keel::usize &rows, keel::usize &cols)
{
    rows = x.dims().rows();
    cols = x.dims().cols();
    if (rows == 0 && cols == 0) { rows = 1; cols = 0; }
}

void outShape(keel::usize inRows, keel::usize inCols, keel::usize outN,
              keel::usize &outRows, keel::usize &outCols)
{
    if (inCols == 1 && inRows > 1) { outRows = outN; outCols = 1; }
    else                            { outRows = 1;   outCols = outN; }
}

inline keel::usize outLenDown(keel::usize N, keel::i32 odd)
{
    return (odd == 0) ? (N / 2) : ((N + 1) / 2);
}
inline keel::usize outLenUp(keel::usize N, keel::i32 odd)
{
    if (N == 0) return 0;
    return (odd == 0) ? (2 * N - 1) : (2 * N + 1);
}
inline bool isMatrix(keel::usize rows, keel::usize cols)
{
    return rows > 1 && cols > 1;
}

} // anonymous

Value dyaddown(const Value &x, keel::i32 odd, char type,
               keel::Allocator *mr)
{
    type = dyad_argcheck(x, odd, type);
    keel::usize rows, cols;
    readShape(x, rows, cols);
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    if (!isMatrix(rows, cols)) {
        const keel::usize N = rows * cols;
        const keel::usize outN = outLenDown(N, odd);
        keel::usize outRows, outCols;
        outShape(rows, cols, outN, outRows, outCols);
        Value y = Value::matrix(outRows, outCols, ValueType::DOUBLE, mr);
        if (outN == 0) return y;
        (void)stem::wavelet::dyaddown_1d(
            xv, odd != 0, keel::MutArrayRef<keel::f64>(y.doubleDataMut(), outN));
        return y;
    }

    const keel::usize outC = outLenDown(cols, odd);
    const keel::usize outR = outLenDown(rows, odd);
    keel::usize resR, resC;
    if (type == 'c')      { resR = rows; resC = outC; }
    else if (type == 'r') { resR = outR; resC = cols; }
    else                  { resR = outR; resC = outC; }

    Value y = Value::matrix(resR, resC, ValueType::DOUBLE, mr);
    if (resR == 0 || resC == 0) return y;
    (void)stem::wavelet::dyaddown_2d(
        keel::MatRef<keel::f64>(xv, rows, cols), odd != 0, mapDyadAxis(type),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.doubleDataMut(), resR * resC), resR, resC));
    return y;
}

Value dyadup(const Value &x, keel::i32 odd, char type,
             keel::Allocator *mr)
{
    type = dyad_argcheck(x, odd, type);
    keel::usize rows, cols;
    readShape(x, rows, cols);
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    if (!isMatrix(rows, cols)) {
        const keel::usize N = rows * cols;
        const keel::usize outN = outLenUp(N, odd);
        keel::usize outRows, outCols;
        outShape(rows, cols, outN, outRows, outCols);
        Value y = Value::matrix(outRows, outCols, ValueType::DOUBLE, mr);
        if (outN == 0) return y;
        (void)stem::wavelet::dyadup_1d(
            xv, odd != 0, keel::MutArrayRef<keel::f64>(y.doubleDataMut(), outN));
        return y;
    }

    const keel::usize outC = outLenUp(cols, odd);
    const keel::usize outR = outLenUp(rows, odd);
    keel::usize resR, resC;
    if (type == 'c')      { resR = rows; resC = outC; }
    else if (type == 'r') { resR = outR; resC = cols; }
    else                  { resR = outR; resC = outC; }

    Value y = Value::matrix(resR, resC, ValueType::DOUBLE, mr);
    if (resR == 0 || resC == 0) return y;
    (void)stem::wavelet::dyadup_2d(
        keel::MatRef<keel::f64>(xv, rows, cols), odd != 0, mapDyadAxis(type),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.doubleDataMut(), resR * resC), resR, resC));
    return y;
}

Value wmaxlev(const Value &N, keel::StringRef wname,
              keel::Allocator *mr)
{
    wmaxlev_argcheck(N, wname);
    auto scratch = keel::get_scratch(mr);
    const auto nv = N.viewDouble(scratch);
    keel::f64 Nmin = nv[0];
    for (keel::usize i = 1; i < nv.size(); ++i) {
        if (nv[i] < Nmin) Nmin = nv[i];
    }

    auto fb = wavelet_filters(wname);
    const keel::usize Lf = fb.Lo_D.size();
    if (Lf < 2)
        throw Error("wmaxlev: filter length must be ≥ 2",
                    0, 0, "wmaxlev", "", "numkit:wmaxlev:filter");

    const keel::usize nmin_u = (Nmin > 0.0) ? keel::as<keel::usize>(Nmin) : 0;
    const keel::f64 L = keel::as<keel::f64>(stem::wavelet::wmaxlev(nmin_u, Lf));
    return Value::scalar(L, mr);
}

} // namespace numkit::wavelet
