// Registration table and dynamic plugin entry point for numkit_wavelet.

#include "wavelet_internal.hpp"

#include <keel/ref.h>

#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::wavelet {

namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;

constexpr BuiltinEntry kWaveletBuiltins[] = {
    entryMulti<"wfilters", 1u, 2u, 4u, &wfilters>(),
    entry<"qmf", &qmf, 1u>(),
    entry<"wrev", &wrev>(),
    entry<"dbwavf", &dbwavf>(),
    entry<"coifwavf", &coifwavf>(),
    entry<"symwavf", &symwavf>(),
    entryMulti<"orthfilt", 1u, 1u, 4u, &orthfilt>(),

    entryMultiOpts<"dwt", 2u, 2u, &dwt>(),
    entry<"idwt", &idwt>(),
    entryMulti<"wavedec", 3u, 4u, 2u, &wavedec>(),
    entry<"waverec", &waverec, 3u>(),
    entry<"appcoef", &appcoef>(),
    entryMulti<"detcoef", 2u, 4u, 32u, &detcoef>(),
    entryMulti<"wenergy", 2u, 2u, 2u, &wenergy>(),
    entry<"upcoef", &upcoef, 3u>(),
    entry<"dyaddown", &dyaddown, 1u>(),
    entry<"dyadup", &dyadup, 1u>(),
    entry<"wmaxlev", &wmaxlev>(),
    entry<"wkeep", &wkeep, 2u>(),
    entry<"wextend", &wextend, 4u>(),
    entryMulti<"haart", 1u, 3u, 2u, &haart>(),
    entry<"ihaart", &ihaart, 2u>(),
    entry<"wrcoef", &wrcoef, 4u>(),

    entryMultiOpts<"dwt2", 2u, 4u, &dwt2>(),
    entry<"idwt2", &idwt2, 5u>(),
    entryMulti<"wavedec2", 3u, 4u, 2u, &wavedec2>(),
    entry<"waverec2", &waverec2, 3u>(),
    entry<"appcoef2", &appcoef2, 3u>(),
    entryMulti<"detcoef2", 4u, 4u, 3u, &detcoef2>(),

    entry<"wthresh", &wthresh>(),
    entry<"wentropy", &wentropy>(),
    entryMulti<"ddencmp", 3u, 3u, 4u, &ddencmp>(),
    entry<"wnoisest", &wnoisest, 1u>(),
    entry<"wdenoise", &wdenoise>(),
    entry<"wpdec", &wpdec, 3u>(),
    entry<"wpcoef", &wpcoef, 1u>(),
    entry<"wprec", &wprec>(),
    entryMulti<"wpsplt", 2u, 2u, 3u, &wpsplt>(),
    entryMulti<"besttree", 1u, 1u, 2u, &besttree>(),

    entryMulti<"swt", 3u, 4u, 2u, &swt>(),
    entry<"iswt", &iswt, 2u>(),
    entry<"modwt", &modwt, 1u>(),
    entry<"imodwt", &imodwt, 1u>(),

    entryMulti<"mexihat", 3u, 3u, 2u, &mexihat>(),
    entryMulti<"morlet", 3u, 3u, 2u, &morlet>(),
    entry<"meyeraux", &meyeraux>(),
    entryMulti<"shanwavf", 5u, 5u, 2u, &shanwavf>(),
    entryMulti<"cmorwavf", 3u, 5u, 2u, &cmorwavf>(),
    entryMulti<"fbspwavf", 6u, 6u, 2u, &fbspwavf>(),
    entryMulti<"gauswavf", 3u, 4u, 2u, &gauswavf>(),
    entryMulti<"cgauwavf", 3u, 4u, 2u, &cgauwavf>(),
    entryMulti<"centfrq", 1u, 3u, 3u, &centfrq>(),
    entry<"scal2frq", &scal2frq, 2u>(),
    entryMultiOpts<"cwt", 1u, 3u, &cwt>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("wavelet", keel::ArrayRef<BuiltinEntry>(kWaveletBuiltins));
}

} // namespace numkit::wavelet

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::wavelet::install(ctx);
    return true;
}
#endif
