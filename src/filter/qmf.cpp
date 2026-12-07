// toolboxes/wavelet/src/filter/qmf.cpp
//
// Wavelet filter helpers: qmf, wrev.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/wavelet.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/wavelet/filter/qmf.hpp>
#include <numkit/wavelet/internal/type_gates.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::wavelet {

namespace {

void readShape(const Value &x, keel::usize &rows, keel::usize &cols)
{
    rows = x.dims().rows();
    cols = x.dims().cols();
    if (rows == 0 && cols == 0) { rows = 1; cols = 0; }
}

void wrev_argcheck(const Value &x)
{
    internal::requireWaveClass(x, "wrev", "X", 1,
                               internal::WvClasses::AnyWithChar,
                               /*allowComplex=*/true);
}

} // anonymous

Value wrev(const Value &x, keel::Allocator *mr)
{
    wrev_argcheck(x);
    if (x.numel() == 0) {
        keel::usize rows, cols;
        readShape(x, rows, cols);
        return (x.type() == ValueType::COMPLEX)
            ? Value::complexMatrix(rows, cols, mr)
            : Value::matrix(rows, cols, x.type(), mr);
    }
    return builtin::flip(x, 0, mr);
}

Value qmf(const Value &x, keel::i32 p, keel::Allocator *mr)
{
    keel::usize rows, cols;
    readShape(x, rows, cols);
    const keel::usize N = rows * cols;
    Value y = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (N == 0) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = x.viewDouble(scratch);
    (void)stem::wavelet::qmf(xv, p, keel::MutArrayRef<keel::f64>(y.doubleDataMut(), N));
    return y;
}

} // namespace numkit::wavelet
