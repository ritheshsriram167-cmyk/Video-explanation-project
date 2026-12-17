from manim import *


class Scene1(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        title = Text("Updating Beliefs with Evidence", font_size=48, color="#F8FAFC").to_edge(UP, buff=0.6)

        prior_box = RoundedRectangle(corner_radius=0.18, width=3.4, height=1.5, color="#3B82F6", stroke_width=4, fill_color="#3B82F6", fill_opacity=0.18)
        prior_txt = Text("Prior Belief", font_size=32, color="#F8FAFC").move_to(prior_box)
        prior_grp = VGroup(prior_box, prior_txt)

        evid_box = RoundedRectangle(corner_radius=0.18, width=3.4, height=1.5, color="#FACC15", stroke_width=4, fill_color="#FACC15", fill_opacity=0.18)
        evid_txt = Text("New Evidence", font_size=32, color="#FACC15").move_to(evid_box)
        evid_grp = VGroup(evid_box, evid_txt)

        post_box = RoundedRectangle(corner_radius=0.18, width=3.6, height=1.5, color="#10B981", stroke_width=4, fill_color="#10B981", fill_opacity=0.18)
        post_txt = Text("Posterior", font_size=32, color="#10B981").move_to(post_box)
        post_grp = VGroup(post_box, post_txt)

        row = VGroup(prior_grp, evid_grp, post_grp).arrange(RIGHT, buff=0.55).scale_to_fit_width(11.8).move_to(UP * 0.4)
        formula = MathTex(r"P(H \mid E) = \frac{P(E \mid H) P(H)}{P(E)}", font_size=42, color="#F8FAFC").next_to(row, DOWN, buff=0.55)

        takeaway = Text("Bayes' rule shrinks possibilities to match evidence.", font_size=30, color="#FACC15").to_edge(DOWN, buff=0.6)

        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(prior_grp), run_time=0.8)
        self.play(FadeIn(evid_grp), run_time=0.8)
        self.play(FadeIn(post_grp), Write(formula), run_time=1.2)
        self.play(Circumscribe(post_grp, color="#10B981"), run_time=0.9)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.0)
