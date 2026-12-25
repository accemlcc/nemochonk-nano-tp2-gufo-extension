#!/usr/bin/env bash
# Copies src/models/nemochonk_nano of a Gufo checkout into this repository and
# adapts it to an extension outside Gufo's tree. README, docs, notices and
# tools stay as they are.
#
#   tools/import-from-gufo.sh /path/to/gufo [REVISION]
set -euo pipefail

gufo=$1
revision=${2:-HEAD}
root=$(cd "$(dirname "$0")/.." && pwd)
from=src/models/nemochonk_nano

cd "$root"
rm -rf hip text vision tests pair nemochonk_*.cpp nemochonk_*.hpp models.lock.json
git -C "$gufo" archive "$revision" "$from" | tar -x --strip-components=3
# Gufo's own test lab and target graph read these two.
rm -rf functional library.json

# The pair's RDMA communicator. Gufo 0.45.0 declares it in its extension API
# (gufo/ext/experimental/tp_communicator.hpp) but doesn't export it to modules,
# so the module carries its own copy. extension.cmake builds it.
mkdir pair
for file in src/runtime/distributed/{pair_communicator,rdma_cable,rdma_gid,rdma_communicator,tp_all_reduce,tp_exchange_kernels.hip,tp_exchange_protocol}.cpp \
  src/runtime/distributed/{rdma_cable,rdma_communicator,rdma_gid,tp_exchange_protocol}.hpp \
  src/platform/os/{net,rdma}.hpp; do
  git -C "$gufo" show "$revision:$file" > "pair/$(basename "$file")"
done
sed -i -E \
  -e 's|#include "src/runtime/distributed/(pair_communicator\|tp_all_reduce\|tp_communicator\|tp_exchange_kernels).hpp"|#include <gufo/ext/experimental/tp_communicator.hpp>|' \
  -e 's|#include "src/runtime/distributed/([a-z_]+.hpp)"|#include "pair/\1"|' \
  -e 's|#include "src/platform/os/(net\|rdma).hpp"|#include "pair/\1.hpp"|' \
  -e 's|#include "src/platform/os/cpu_topology.hpp"|#include <gufo/ext/experimental/cpu_topology.hpp>|' \
  -e 's|#include "src/ext/text_tp.hpp"|#include <gufo/ext/experimental/text_tp.hpp>|' \
  pair/*

# Own headers from the extension's root, Gufo's from its public API.
grep -rlE '#include "src/' --include='*.cpp' --include='*.hpp' --include='*.hip' . |
  xargs sed -i \
    -e 's|#include "src/models/nemochonk_nano/|#include "|' \
    -e 's|#include "src/formats/image/image.hpp"|#include <gufo/ext/image.hpp>|'
sed -i 's|\${PROJECT_SOURCE_DIR}|${GUFO_EXTENSION_BUILD_ROOT}|' extension.cmake

cat >> extension.cmake <<'CMAKE'

# The pair's RDMA communicator (pair/, copied from Gufo's
# src/runtime/distributed). Only a module needs it: compiled into Gufo, the
# extension links Gufo's own.
if(TARGET gufo_nemochonk_nano_hip AND "nemochonk_nano" IN_LIST GUFO_EXTENSION_MODULES)
  target_sources(gufo_nemochonk_nano_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/pair_communicator.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/rdma_cable.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/rdma_communicator.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/rdma_gid.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/tp_all_reduce.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/pair/tp_exchange_protocol.cpp")
  gufo_extension_hip_sources(gufo_nemochonk_nano_hip
    SOURCES pair/tp_exchange_kernels.hip.cpp)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk_nano)
CMAKE

python3 -I - <<'PY'
import json

with open("extension.json") as f:
    manifest = json.load(f)
manifest["version"] = "0.2.0"
# pair/ holds copies of private Gufo headers, so accept only the revision they
# come from (Gufo 0.45.0). Import again for a newer Gufo.
manifest["api_version"] = ">= 0.3.138, < 0.3.139"
manifest["platforms"] = ["linux"]
manifest["docs"]["guide"] = "README.md"
with open("extension.json", "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
PY

if grep -rnE '#include "src/' --include='*.cpp' --include='*.hpp' --include='*.hip' .; then
  echo "private Gufo headers left, see above" >&2
  exit 1
fi
