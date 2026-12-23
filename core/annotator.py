"""OpenCV frame renderer for bounding boxes, labels, links, and FPS overlay."""

from __future__ import annotations

from typing import Any, Sequence

from models.entities import DetectedFace, DetectedObject, TrackedPerson


class FrameAnnotator:
    """Draws detection overlays onto a copy of a BGR frame."""

    def annotate(
        self,
        frame: Any,
        tracked_persons: Sequence[TrackedPerson],
        unassigned_items: Sequence[DetectedObject],
        faces: Sequence[DetectedFace],
        fps: float = 0.0,
    ) -> Any:
        if frame is None:
            return None
        try:
            import cv2
        except ImportError:
            return frame

        canvas = frame.copy()

        # Draw tracked persons and their carried items
        for person in tracked_persons:
            is_known = person.person_id is not None and person.person_name != "Unknown"
            color = (46, 204, 113) if is_known else (0, 165, 255)  # BGR: green vs orange
            bb = person.bbox
            cv2.rectangle(canvas, (bb.x1, bb.y1), (bb.x2, bb.y2), color, 2)

            items_summary = ", ".join(person.item_labels) if person.carried_items else "No item"
            header = f"#{person.track_id} {person.person_name} | {items_summary}"
            self._draw_label(canvas, header, bb.x1, max(20, bb.y1 - 8), color)

            px, py = (int(v) for v in bb.center)
            for item in person.carried_items:
                ib = item.bbox
                item_color = (255, 200, 0)  # Cyan-ish BGR
                cv2.rectangle(canvas, (ib.x1, ib.y1), (ib.x2, ib.y2), item_color, 2)
                self._draw_label(
                    canvas,
                    f"{item.label} {item.confidence:.2f}",
                    ib.x1,
                    max(20, ib.y1 - 6),
                    item_color,
                )
                ix, iy = (int(v) for v in ib.center)
                cv2.line(canvas, (px, py), (ix, iy), color, 1, cv2.LINE_AA)

        # Draw unassigned items (gray/yellow)
        for item in unassigned_items:
            ib = item.bbox
            color = (180, 180, 180)
            cv2.rectangle(canvas, (ib.x1, ib.y1), (ib.x2, ib.y2), color, 1)
            self._draw_label(
                canvas,
                f"{item.label} {item.confidence:.2f}",
                ib.x1,
                max(20, ib.y1 - 6),
                color,
            )

        # Draw face boxes
        for face in faces:
            fb = face.bbox
            fcolor = (80, 220, 100) if face.is_known else (60, 80, 240)
            cv2.rectangle(canvas, (fb.x1, fb.y1), (fb.x2, fb.y2), fcolor, 2)
            label = (
                f"{face.person_name} ({face.similarity:.2f})"
                if face.is_known
                else "Unknown"
            )
            self._draw_label(canvas, label, fb.x1, min(canvas.shape[0] - 8, fb.y2 + 18), fcolor)

        # Draw FPS badge at top-left
        fps_text = f"FPS: {fps:.1f}"
        cv2.rectangle(canvas, (10, 10), (135, 40), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            fps_text,
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
        return canvas

    @staticmethod
    def _draw_label(canvas: Any, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        import cv2

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        x = max(0, x)
        y = max(th + 4, y)
        cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 6, y + baseline), color, -1)
        cv2.putText(
            canvas,
            text,
            (x + 3, y - 2),
            font,
            scale,
            (15, 15, 15),
            thickness,
            cv2.LINE_AA,
        )
