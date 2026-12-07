import streamlit as st

from src.segment_extractor.core import (
    ImageProcessor,
    PathGenerator,
    load_grayscale_image,
    segments_to_json,
)
from src.segment_extractor.ui.visualization import plot_points, plot_segments


class App:
    """Streamlit web application for interactive image-to-segment extraction."""

    def column_1(self) -> ImageProcessor:
        """Render Canny edge-detection sliders and return a configured ImageProcessor."""
        st.subheader("Edge Detection")
        t1 = st.slider("Threshold 1 (Canny)", 0, 255, 20)
        t2 = st.slider("Threshold 2 (Canny)", 0, 255, 50)
        return ImageProcessor(threshold_1=t1, threshold_2=t2)

    def column_2(self) -> PathGenerator:
        """Render chaining/RDP/sorting controls and return a configured PathGenerator."""
        st.subheader("Chaining & Simplification")
        dist_threshold = st.slider("Chaining radius (px)", 1, 20, 5)
        eps = st.slider("RDP epsilon", 0.1, 10.0, 2.0)
        normalize = st.checkbox("Normalize points (0-1 range)", value=True)
        allow_reverse = st.checkbox("Allow stroke reversal (shorter travel)", value=True)
        return PathGenerator(
            distance_threshold=float(dist_threshold),
            rdp_eps=float(eps),
            normalize=normalize,
            allow_reverse=allow_reverse,
        )

    def run(self) -> None:
        """Execute the Streamlit UI: upload image, tune parameters, preview, and download JSON."""
        st.set_page_config(page_title="Segment Generator", layout="wide")
        st.title("Segment Generator for SCARA Drawing")

        uploaded_file = st.file_uploader(
            "Upload your image:",
            type=["jpg", "jpeg", "png", "bmp"],
        )
        if not uploaded_file:
            return

        img = load_grayscale_image(uploaded_file.read())
        st.image(img, caption="Grayscale Input", use_container_width=True)
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            img_processor = self.column_1()
        with col2:
            path_generator = self.column_2()

        if st.button("Process Image"):
            edge_points = img_processor.extract_edges(img)
            result = path_generator.generate(edge_points)

            st.subheader("Extracted Edge Points")
            st.write(f"{len(edge_points)} points")
            st.pyplot(plot_points(edge_points))

            st.subheader("Raw Chained Segments")
            st.write(f"{len(result.raw_segments)} segments")
            st.pyplot(plot_segments(result.raw_segments))

            st.subheader("Simplified & Sorted Segments")
            n_pts = sum(len(s) for s in result.sorted_segments)
            st.write(f"{n_pts} points across {len(result.sorted_segments)} segments")
            st.pyplot(plot_segments(result.sorted_segments, show_travel=True))

            st.download_button(
                label="Download JSON",
                data=segments_to_json(result.sorted_segments),
                file_name="segments.json",
                mime="application/json",
            )
