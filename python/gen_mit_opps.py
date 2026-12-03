#!/usr/bin/env python3
"""Wrap official/MIT benchmark bots from chen-006/meow-ai-arena into isolated headers for in-process VecEnv training."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get_mit_opponents(arena_repo: Path) -> list[tuple[str, Path]]:
    return [
        ("undertow", arena_repo / "community/boomerang/saner123321__undertow/bot.cpp"),
        ("astra_ep12", arena_repo / "boomerang-team/bots/gpt-6.2-astra/player.cpp"),
        ("astra_ep11", arena_repo / "boomerang/bots/gpt-6.2-astra/player.cpp"),
        ("neon_vortex", arena_repo / "community/boomerang/mattewsx__neon-vortex/bot.cpp"),
        ("sword", arena_repo / "community/boomerang/assdbdbdgghyu-alt__sword/bot.cpp"),
        ("neon_ml", arena_repo / "community/boomerang/luered970904-dev__neon-ml/bot.cpp"),
        ("astra_solo", arena_repo / "community/boomerang/yvesooi09__astra-solo/bot.cpp"),
        ("riptide", arena_repo / "community/boomerang/zzhou23__riptide/bot.cpp"),
        ("return_arc", arena_repo / "community/boomerang/naihe0__return-arc/bot.cpp"),
        ("fable_ep11", arena_repo / "boomerang/bots/claude-fable-5.2/player.cpp"),
        ("opus_ep12", arena_repo / "boomerang-team/bots/claude-opus-5.5/player.cpp"),
        ("glm_ep12", arena_repo / "boomerang-team/bots/glm-5.3/player.cpp"),
    ]


def wrap_opponent(name: str, src_path: Path) -> str:
    raw = src_path.read_text(encoding="utf-8")
    m = re.search(r"DART_MAIN\(([^)]+)\)", raw)
    if not m:
        raise RuntimeError(f"Could not find DART_MAIN(...) in {src_path}")
    bot_type = m.group(1).strip()

    includes = []
    body_lines = []
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("#include "):
            includes.append(line)
        elif s.startswith("DART_MAIN("):
            continue
        else:
            body_lines.append(line)

    inc_block = "\n".join(dict.fromkeys(includes))
    body_block = "\n".join(body_lines).replace("std::cerr", "_silent_cerr")
    return f"""#pragma once
#define DART_NO_MAIN
{inc_block}
#include <memory>

namespace opp_{name} {{
struct _SilentCerr {{
    template<typename T> _SilentCerr& operator<<(const T&) {{ return *this; }}
    _SilentCerr& operator<<(std::ostream& (*)(std::ostream&)) {{ return *this; }}
}};
inline _SilentCerr _silent_cerr;
{body_block}

struct Wrapper final : public ::OppBotBase {{
    {bot_type} bot;
    const dart::GameInfo* gip = nullptr;
    void init(const dart::GameInfo& gi) override {{
        gip = &gi;
        dart::current_info() = gip;
        dart::call_init(bot, gi, 0);
    }}
    dart::Action decide(const dart::Obs& o) override {{
        dart::current_info() = gip;
        return bot.decide(o);
    }}
}};

inline std::unique_ptr<::OppBotBase> create() {{
    return std::make_unique<Wrapper>();
}}
}} // namespace opp_{name}
#ifdef HOLD_B
#undef HOLD_B
#endif
#ifdef HOLD_MIN
#undef HOLD_MIN
#endif
#ifdef HOLD_RND
#undef HOLD_RND
#endif
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena-repo", type=Path, required=True, help="Local clone of https://github.com/chen-006/meow-ai-arena")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "build" / "opps")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, path in get_mit_opponents(args.arena_repo):
        if not path.exists():
            raise FileNotFoundError(f"Missing MIT opponent source: {path}")
        txt = wrap_opponent(name, path)
        out_path = args.out_dir / f"opp_{name}.hpp"
        out_path.write_text(txt, encoding="utf-8", newline="\n")
        print(f"Generated {out_path} ({len(txt):,} chars)")


if __name__ == "__main__":
    main()
