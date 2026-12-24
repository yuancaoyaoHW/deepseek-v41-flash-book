"""Chapter 12B. Exercise four pinned C++ helpers without a live 3FS cluster.

Pass a path to the official 3FS Git repo at the revision from sources/commits.json.
Only the named functions below come from upstream. Networking, logging, topology
and response objects are fixtures. No file I/O, RDMA or replica protocol is tested.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def extract(repo):
    revision = json.loads((ROOT / "sources/commits.json").read_text())["3FS"]["commit"]
    if revision != "1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03":
        raise ValueError("Recheck the excerpts before testing another revision")

    def lines(path, start, end):
        data = subprocess.check_output(
            ["git", "-C", str(repo), "cat-file", "blob", f"{revision}:src/{path}"],
            text=True,
        )
        return "\n".join(data.splitlines()[start - 1:end]) + "\n"

    return (
        lines("client/kvcache/KvCacheRead.cc", 30, 90)
        + lines("client/storage/StorageClient.h", 408, 423)
        + lines("mgmtd/service/updateChain.cc", 5, 104)
        + "}\n"  # hf3fs::mgmtd
    )


FIXTURES = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using ETag = std::string;
enum class StatusCode { kOK, kChunkNotFound, kTimeout };
using StorageClientCode = StatusCode;
enum class ECFragmentReadStatus { kSuccess, kDefinitiveFailure, kTransientError };
struct ReadIO {
  StatusCode code;
  struct { ETag etag; } result;
  StatusCode statusCode() const { return code; }
};

namespace flat {
struct RoutingInfo { unsigned available; };
enum class PublicTargetState { SERVING, SYNCING, WAITING, OFFLINE, LASTSRV };
enum class LocalTargetState { ONLINE, UPTODATE, OFFLINE };
}
namespace hf3fs::storage::client::blob {
bool chainAvailable(const flat::RoutingInfo& info, unsigned i) {
  return info.available & (1u << i);
}
}
template <typename T> using Result = std::optional<T>;
#define MAKE_ERROR_F(...) std::nullopt
#define XLOGF_IF(...) ((void)0)
namespace robin_hood = std;
struct ChainTargetInfoEx {
  int id;
  flat::PublicTargetState publicState;
  flat::LocalTargetState localState;
};
"""

CASES = r"""
int main() {
  using namespace hf3fs::mgmtd;
  // Generate the serving order, including B's return and the all-offline case.
  const auto initial = std::vector<ChainTargetInfoEx>{
    {1, PS::SERVING, LS::UPTODATE}, {2, PS::SERVING, LS::UPTODATE}, {3, PS::SERVING, LS::UPTODATE}
  };
  auto chain = initial;
  chain[1].localState = LS::OFFLINE;
  chain = generateNewChain(chain);
  assert(chain[0].id == 1 && chain[1].id == 3 && chain[2].id == 2);
  assert(chain[2].publicState == PS::OFFLINE);
  chain[2].localState = LS::ONLINE;
  chain = generateNewChain(chain);
  assert(chain[2].id == 2 && chain[2].publicState == PS::SYNCING);
  chain[2].localState = LS::UPTODATE;
  chain = generateNewChain(chain);
  assert(chain[2].publicState == PS::SERVING);
  for (auto& t : chain) t.localState = LS::OFFLINE;
  chain = generateNewChain(chain);
  assert(chain[0].id == 1 && chain[0].publicState == PS::LASTSRV);
  chain[1].localState = LS::ONLINE;
  chain = generateNewChain(chain);
  assert(chain[1].publicState == PS::WAITING);
  std::cout << "generateNewChain: ACB, B offline -> syncing -> serving, LASTSRV + WAITING OK\n";

  // Six distinct chains. Cover every availability mask, with 0/1/2 extra reads.
  std::array<unsigned,6> ids{0,1,2,3,4,5};
  for (unsigned mask=0; mask<64; ++mask) {
    std::vector<unsigned> expected;
    for (auto i : ids) if (mask & (1u << i)) expected.push_back(i);
    for (unsigned extra=0; extra<=2; ++extra) {
      auto sel = selectFragmentsToRead(flat::RoutingInfo{mask}, ids, 4, 2, extra, true, 0);
      assert(sel.has_value() == (expected.size() >= 4));
      if (sel) {
        assert(sel->size() == std::min<std::size_t>(4+extra, expected.size()));
        assert(std::equal(sel->begin(), sel->end(), expected.begin()));
      }
    }
  }
  std::cout << "selectFragmentsToRead: 192 routing / extra combinations OK\n";

  using S = ECFragmentReadStatus;
  const ReadIO replies[] = {
    {StatusCode::kOK, {"E7"}}, {StatusCode::kOK, {"E6"}},
    {StatusCode::kChunkNotFound, {""}}, {StatusCode::kTimeout, {""}}
  };
  const S expected[] = {S::kSuccess, S::kDefinitiveFailure, S::kDefinitiveFailure, S::kTransientError};
  for (unsigned code=0; code<4096; ++code) {
    ReadQuorum first(4, "E7");
    unsigned count = 0;
    for (unsigned i=0; i<6; ++i) {
      auto index = (code >> (2*i)) & 3;
      const auto& r = replies[index];
      assert(classifyFragmentRead(r, "E7") == expected[index]);
      if (i < 5) {
        if (r.code == StatusCode::kOK) first.recordSuccess(r.result.etag);
        if (index == 0) ++count;
        assert(first.isSatisfied() == (count >= 4));
      } else {
        ReadQuorum supplement(4, "E7", count);
        if (r.code == StatusCode::kOK) supplement.recordSuccess(r.result.etag);
        assert(supplement.isSatisfied() == (count + (index == 0) >= 4));
      }
    }
  }
  std::cout << "classifyFragmentRead + ReadQuorum: 4096 response combinations OK\n";
}
"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 scripts/check_3fs_rules.py /path/to/3FS")
    source = FIXTURES + extract(Path(sys.argv[1])) + CASES
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "test-3fs"
        subprocess.run(
            [os.getenv("CXX", "c++"), "-std=c++20", "-x", "c++", "-", "-o", str(binary)],
            input=source, text=True, check=True,
        )
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
