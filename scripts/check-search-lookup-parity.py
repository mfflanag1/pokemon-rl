"""Compare both actual Rust search implementations with a common test-only RNG."""
import importlib
import json
import subprocess
from pathlib import Path

profile = importlib.import_module("profile-fixed-search")
out=profile.OUT
build=out/"build"
source=profile.ROOT/"artifacts/reviews/f38-teacher-compatibility/native-source/poke_engine-0.0.48"
test=build/"src/bin"
test.mkdir(exist_ok=True)
for name,folder in [("stock",source),("candidate",build)]:
    code=(folder/"src/mcts.rs").read_text()
    assert code.count("let mut rng = rng();")==1
    code=code.replace("let mut rng = rng();","let mut rng = rand::rngs::StdRng::seed_from_u64(72001);")
    (out/f"parity-{name}.rs").write_text(code)
program = """
pub use poke_engine::{engine,instruction,state};
mod stock { include!("../../../parity-stock.rs"); }
mod candidate { include!("../../../parity-candidate.rs"); }
fn main() {
    use std::io::{self,BufRead};
    use std::time::Duration;
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut a = state::State::deserialize(&line);
        let mut b = a.clone();
        let (one,two) = a.root_get_all_options();
        let x = stock::perform_mcts(&mut a,one.clone(),two.clone(),Duration::ZERO,5000);
        let y = candidate::perform_mcts(&mut b,one,two,Duration::ZERO,5000);
        assert_eq!(x.iteration_count,5000);
        assert_eq!(x.iteration_count,y.iteration_count);
        assert_eq!(a.serialize(),b.serialize());
        for (left,right) in [(x.s1,y.s1),(x.s2,y.s2)] {
            assert_eq!(left.len(),right.len());
            for (u,v) in left.iter().zip(right.iter()) {
                assert_eq!(u.move_choice,v.move_choice);
                assert_eq!(u.visits,v.visits);
                assert_eq!(u.total_score.to_bits(),v.total_score.to_bits());
            }
        }
    }
}
"""
(test/"f72_parity.rs").write_text(program)
data=json.loads((out/"worlds.json").read_bytes())
lines=[w for c in data for w in c["worlds"]]
subprocess.run(["cargo","+1.87","run","--quiet","--release","--locked","--offline","--manifest-path",
    str(build/"Cargo.toml"),"--bin","f72_parity","--features","terastallization"],
    input="\n".join(lines)+"\n",text=True,check=True)
profile.save(out/"parity.json",dict(worlds=len(lines),iterations_per_world=5000,
    checks="Same roots, root visit counts, bitwise total scores for every choice on both sides, and identical returned state. RNG seeded in test-only copies."))
