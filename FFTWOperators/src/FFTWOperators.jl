module FFTWOperators

using AbstractOperators, FFTL, LinearAlgebra
using Base.Cartesian: @ncall
using Polyester: @batch
using FastBroadcast: @..
import LinearAlgebra: mul!
import Base: size, ndims

import AbstractOperators:
    _normalize_array_type,
    _array_wrapper_type,
    domain_type,
    codomain_type,
    fun_name,
    get_normal_op,
    allocate_in_domain,
    allocate_in_codomain,
    domain_array_type,
    codomain_array_type,
    can_be_combined,
    combine,
    is_thread_safe,
    is_AcA_diagonal,
    is_AAc_diagonal,
    diag_AcA,
    diag_AAc,
    is_orthogonal,
    is_invertible,
    is_full_row_rank,
    is_full_column_rank,
    is_symmetric,
    has_fast_opnorm,
    check,
    is_threaded,
    supports_threading,
    _resolve_threaded,
    _is_cpu_array,
    _elementwise_threaded,
    threading_threshold,
    THRESHOLD_MEMORY_BOUND,
    _copy_operator_impl

"""
	fftw_threading_threshold(kind::Symbol) -> Int

Element count at which threading a transform of this `kind` starts to pay.

PROVENANCE: measured on 2026-11-29 with FFTL 0.3.4 (AMD EPYC 7763, 16 cores of one node,
threads unpinned), timing `mul!` of a plan built with one thread against the same transform
planned with every thread, in processes started with `-t 2`, `-t 4`, `-t 8` and `-t 16`.
Sizes are powers of two from 2^10 to 2^20, `Float32` and `Float64`, 1D, square 2D and (c2c)
2D over 8 coils. The threshold is the smallest swept size from which threading is never
slower at any of those thread counts; the worst case below it and the range at it:

| kind | worst below the threshold | threshold | at the threshold |
|---|---|---|---|
| `:c2c` (DFT/IDFT) | 0.80x (32x32, 4 threads) | 2^16 | 1.0x (1D) to 2.0x (256x256) |
| `:r2r` (DCT/IDCT) | 0.95x (32x32) | 2^16 | 1.0x (1D) to 2.4x (256x256) |
| `:r2c` (RDFT/IRDFT) | 0.89x (2^14, 16 threads) | 2^16 | 1.0x (1D) to 2.5x (256x256) |

FFTL keeps a 1D c2c or r2c transform below 2^15 on one thread whatever it is given, which is
why those rows show no loss there. A 1D r2r transform is the exception the table cannot
express: threaded, it measures 0.22x-0.91x from 2^17 at every thread count, so a
one-dimensional DCT is always planned serial (see `_fftw_num_threads`).
"""
fftw_threading_threshold(kind::Symbol) = 2^16

"""
	_fftw_num_threads(kind, num_threads, threaded, x) -> Int

Resolve the plan-time thread count for a transform of `x`.

`num_threads` is FFTW.jl's vocabulary and is an explicit **command**: given, it wins
outright, which keeps an escape hatch for callers who know what they want. `threaded` is the
package-wide keyword and follows the package-wide rule -- `false` vetoes, `true`/`nothing`
enable subject to the policy above. See `AbstractOperators._resolve_threaded`.

A device array always gets 1, whatever was asked: its plan runs on the device, which has no
CPU thread count, so `is_threaded` must report `false`. A one-dimensional r2r transform gets 1
as well, unless `num_threads` asks otherwise (see [`fftw_threading_threshold`](@ref)).
"""
function _fftw_num_threads(kind::Symbol, num_threads, threaded::Bool, x::AbstractArray)
    _is_cpu_array(x) || return 1
    num_threads !== nothing && return Int(num_threads)
    kind === :r2r && ndims(x) == 1 && return 1
    n = length(x)
    use = _resolve_threaded(threaded) do
        Threads.nthreads() > 1 && n >= fftw_threading_threshold(kind)
    end
    return use ? Threads.nthreads() : 1
end

include("DFT.jl")
include("RDFT.jl")
include("IRDFT.jl")
include("DCT.jl")
include("Shift.jl")
include("combination_rules.jl")

end # module FFTWOperators
