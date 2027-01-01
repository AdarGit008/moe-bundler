#!/usr/bin/env bash
# Build the Phase-0 microbenchmark harness.
#   - build/mb_proxy       : standalone dense-f32 layout-only proxy (always built)
#   - build/mb_core_test   : unit tests for shared layout/chooser/cost-model core
#   - build/mb_ggml        : faithful IQ3_XXS ggml harness (built when ggml is found)
#
# ggml discovery can be overridden with:
#   GGML_ROOT=/path/to/llama.cpp   (looks for ggml/include and libs under build/)
#   GGML_INCLUDE_DIR=/path/ggml/include
#   GGML_LIB_DIR=/path/to/dir/with/libggml*.so
# If ggml is not found (or the faithful harness fails to compile/link), the proxy
# is still built and used by run.sh.
set -euo pipefail
cd "$(dirname "$0")"

CC="${CC:-cc}"
CXX="${CXX:-c++}"
CFLAGS="${CFLAGS:--O3 -std=c11 -Wall -Wextra -pthread}"
LDLIBS="${LDLIBS:--pthread -lm}"

mkdir -p build

echo "== building proxy + core =="
$CC $CFLAGS -Isrc -c src/mb_core.c   -o build/mb_core.o
$CC $CFLAGS -Isrc -c src/mb_cli.c    -o build/mb_cli.o
$CC $CFLAGS -Isrc -c src/mb_pool.c   -o build/mb_pool.o
$CC $CFLAGS -Isrc -c src/mb_proxy.c  -o build/mb_proxy.o
$CC $CFLAGS -Isrc -c src/mb_core_test.c -o build/mb_core_test.o
$CC $CFLAGS build/mb_proxy.o build/mb_core.o build/mb_cli.o build/mb_pool.o \
    -o build/mb_proxy $LDLIBS
$CC $CFLAGS build/mb_core_test.o build/mb_core.o -o build/mb_core_test $LDLIBS

# ------------------------------------------------------------------ #
# Optional faithful ggml path
# ------------------------------------------------------------------ #
rm -f build/mb_ggml build/mb_ggml.o build/ggml.env

find_include_dir() {
    local candidates=()
    [ -n "${GGML_INCLUDE_DIR:-}" ] && candidates+=("$GGML_INCLUDE_DIR")
    [ -n "${GGML_ROOT:-}" ] && candidates+=("$GGML_ROOT/ggml/include" "$GGML_ROOT/include")
    [ -n "${LLAMA_CPP_DIR:-}" ] && candidates+=("$LLAMA_CPP_DIR/ggml/include" "$LLAMA_CPP_DIR/include")
    [ -n "${HOME:-}" ] && candidates+=("$HOME/llama.cpp/ggml/include" "$HOME/llama.cpp/include")
    candidates+=("/opt/llama.cpp/ggml/include" "/usr/local/llama.cpp/ggml/include" "/usr/local/include")
    local d
    for d in "${candidates[@]}"; do
        if [ -f "$d/ggml.h" ] && [ -f "$d/ggml-backend.h" ] && [ -f "$d/ggml-cpu.h" ]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    return 1
}

find_lib_dir() {
    if [ -n "${GGML_LIB_DIR:-}" ] && [ -d "$GGML_LIB_DIR" ]; then
        printf '%s\n' "$GGML_LIB_DIR"
        return 0
    fi
    local roots=()
    [ -n "${GGML_ROOT:-}" ] && roots+=("$GGML_ROOT")
    [ -n "${LLAMA_CPP_DIR:-}" ] && roots+=("$LLAMA_CPP_DIR")
    [ -n "${HOME:-}" ] && roots+=("$HOME/llama.cpp")
    roots+=("/opt/llama.cpp" "/usr/local/llama.cpp")
    local r d
    for r in "${roots[@]}"; do
        for d in "$r/build/bin" "$r/build/lib" "$r/build/ggml/src" "$r/build" "$r"; do
            if [ -d "$d" ] && ls "$d"/libggml*.so* >/dev/null 2>&1; then
                printf '%s\n' "$d"
                return 0
            fi
        done
    done
    for r in "${roots[@]}"; do
        for d in "$r/build/bin" "$r/build/lib" "$r/build/ggml/src" "$r/build" "$r"; do
            if [ -d "$d" ] && ls "$d"/libggml*.a >/dev/null 2>&1; then
                printf '%s\n' "$d"
                return 0
            fi
        done
    done
    return 1
}

build_ggml() {
    local inc lib
    inc="$(find_include_dir)" || { echo "ggml headers not found"; return 1; }
    lib="$(find_lib_dir)" || { echo "ggml libraries not found"; return 1; }
    echo "ggml include: $inc"
    echo "ggml lib dir: $lib"

    $CC $CFLAGS -I"$inc" -Isrc -c src/mb_ggml.c -o build/mb_ggml.o

    local objs="build/mb_ggml.o build/mb_core.o build/mb_cli.o build/mb_pool.o"
    local extra=()
    local has_sh_cpu=0 has_sh_base=0 has_sh_ggml=0
    if [ -e "$lib/libggml-cpu.so" ] || ls "$lib"/libggml-cpu.so.* >/dev/null 2>&1; then
        has_sh_cpu=1
    fi
    if [ -e "$lib/libggml-base.so" ] || ls "$lib"/libggml-base.so.* >/dev/null 2>&1; then
        has_sh_base=1
    fi
    if [ -e "$lib/libggml.so" ] || ls "$lib"/libggml.so.* >/dev/null 2>&1; then
        has_sh_ggml=1
    fi

    if [ "$has_sh_cpu" = 1 ] && [ "$has_sh_base" = 1 ]; then
        extra=("-L$lib" "-Wl,-rpath,$lib" "-Wl,--no-as-needed" "-lggml-cpu" "-lggml-base")
        [ "$has_sh_ggml" = 1 ] && extra+=("-lggml")
    elif [ "$has_sh_ggml" = 1 ]; then
        extra=("-L$lib" "-Wl,-rpath,$lib" "-lggml")
    fi

    if [ ${#extra[@]} -gt 0 ]; then
        if $CXX -o build/mb_ggml $objs "${extra[@]}" -pthread -lm -ldl 2>build/ggml_build.log; then
            cat > build/ggml.env <<EOF
MB_GGML_AVAILABLE=1
MB_GGML_LIB_DIR=$lib
EOF
            rm -f build/ggml_build.log
            return 0
        fi
        echo "shared link failed; trying static archives"
        tail -n 5 build/ggml_build.log || true
    fi

    # Static archives fallback
    local libs=()
    local f
    for f in "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a"; do
        [ -f "$f" ] && libs+=("$f")
    done
    if [ ${#libs[@]} -gt 0 ]; then
        if $CXX -o build/mb_ggml $objs -Wl,--start-group "${libs[@]}" -Wl,--end-group \
              -pthread -lm -ldl -lgomp 2>>build/ggml_build.log; then
            cat > build/ggml.env <<EOF
MB_GGML_AVAILABLE=1
MB_GGML_LIB_DIR=$lib
EOF
            rm -f build/ggml_build.log
            return 0
        fi
        echo "static link failed"
        tail -n 5 build/ggml_build.log || true
    fi
    rm -f build/mb_ggml build/mb_ggml.o
    return 1
}

echo "== detecting ggml (faithful IQ3_XXS path) =="
if build_ggml; then
    echo "built faithful harness: build/mb_ggml"
else
    echo "ggml not available (or faithful harness failed to build); proxy will be used."
    echo "See build/ggml_build.log if a ggml install was expected."
fi

echo "build complete:"
ls -1 build/mb_proxy build/mb_core_test 2>/dev/null
[ -x build/mb_ggml ] && echo "build/mb_ggml"
exit 0
