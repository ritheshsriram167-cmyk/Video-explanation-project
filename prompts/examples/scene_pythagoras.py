from manim import *


class Scene1(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        title = Text("Why Pythagoras Works", font_size=48, color="#F8FAFC").to_edge(UP, buff=0.6)

        tri = Polygon(
            [-1.8, -1.0, 0],
            [1.4, -1.0, 0],
            [-1.8, 1.2, 0],
            color="#3B82F6",
            stroke_width=5,
            fill_color="#3B82F6",
            fill_opacity=0.2,
        )
        a_lbl = Text("a", font_size=34, color="#93C5FD").next_to(tri, LEFT, buff=0.3)
        b_lbl = Text("b", font_size=34, color="#93C5FD").next_to(tri, DOWN, buff=0.3)
        c_lbl = Text("c", font_size=34, color="#FACC15").move_to([0.1, 0.35, 0])
        diagram = VGroup(tri, a_lbl, b_lbl, c_lbl).move_to(LEFT * 2.5 + UP * 0.1)

        eq1 = MathTex(r"a^2 + b^2", font_size=52, color="#3B82F6")
        eq2 = MathTex(r"a^2 + b^2 = c^2", font_size=52, color="#10B981")
        eq_group = VGroup(eq1).move_to(RIGHT * 2.8 + UP * 0.1)
        eq2.move_to(eq_group.get_center())

        takeaway = Text("Area on the two legs equals area on the hypotenuse.", font_size=30, color="#FACC15").to_edge(DOWN, buff=0.6)

        self.play(Write(title), run_time=1.0)
        self.play(Create(tri), FadeIn(a_lbl, b_lbl, c_lbl), run_time=1.2)
        self.wait(0.8)
        self.play(Write(eq1), run_time=0.9)
        self.play(ReplacementTransform(eq1, eq2), run_time=1.1)
        self.play(Circumscribe(eq2, color="#FACC15"), run_time=0.9)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.0)
