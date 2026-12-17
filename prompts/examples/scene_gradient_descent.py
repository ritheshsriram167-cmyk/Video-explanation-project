from manim import *


class Scene1(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        title = Text("Following the Slope Downhill", font_size=48, color="#F8FAFC").to_edge(UP, buff=0.6)
        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[0, 6, 2],
            x_length=6.8,
            y_length=3.6,
            axis_config={"color": "#94A3B8", "stroke_width": 3},
        ).move_to(ORIGIN + UP * 0.1)

        curve = axes.plot(lambda x: 0.55 * x * x + 0.5, color="#3B82F6", stroke_width=5)
        dot = Dot(axes.c2p(-2.3, 0.55 * 5.29 + 0.5), color="#FACC15", radius=0.14)
        min_dot = Dot(axes.c2p(0.0, 0.5), color="#10B981", radius=0.14)
        step_note = MathTex(r"w \leftarrow w - \eta \nabla L(w)", font_size=40, color="#FACC15").next_to(axes, RIGHT, buff=0.4)
        if step_note.get_right()[0] > 6.4:
            step_note.next_to(axes, UP, buff=0.2)
            axes.shift(DOWN * 0.35)
            curve.shift(DOWN * 0.35)
            dot.shift(DOWN * 0.35)
            min_dot.shift(DOWN * 0.35)

        highlight = SurroundingRectangle(min_dot, color="#10B981", buff=0.2, stroke_width=4)
        takeaway = Text("Move opposite the gradient to reach minimum loss.", font_size=30, color="#10B981").to_edge(DOWN, buff=0.6)

        self.play(Write(title), run_time=1.0)
        self.play(Create(axes), Create(curve), run_time=1.3)
        self.play(FadeIn(dot), Write(step_note), run_time=1.0)
        self.play(dot.animate.move_to(min_dot.get_center()), run_time=1.6)
        self.play(Create(highlight), Indicate(min_dot), run_time=0.9)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.0)
