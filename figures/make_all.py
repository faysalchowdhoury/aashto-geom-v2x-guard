"""Render all five figures (run after experiments.summarize)."""
from figures import fig1_pipeline, fig2_drift_bound, fig3_corridor, fig4_detectors, fig5_scspv

if __name__ == "__main__":
    for m in (fig1_pipeline, fig2_drift_bound, fig3_corridor, fig4_detectors, fig5_scspv):
        m.main()
        print("done", m.__name__)
