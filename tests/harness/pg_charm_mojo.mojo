"""The program prints am3_mojo's photo-hadronic charm production steps
(tests/unit/test_added_processes.py)."""

from am3_mojo.physics.proton_gamma.charm import pg_charm_steps


def main():
    for st in pg_charm_steps():
        print("step", st.emin, st.emax, st.sigma, st.mtype)
        for k in range(len(st.parts)):
            ref p = st.parts[k]
            var line = String("part")
            for s in range(8):
                line += String(" ", p.chi[s])
            for s in range(8):
                line += String(" ", p.mp[s])
            for s in range(8):
                line += String(" ", p.mn[s])
            print(line)
