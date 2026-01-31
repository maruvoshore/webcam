import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import base64
from ultralytics import YOLO
from streamlit_drawable_canvas import st_canvas

# 페이지 설정
st.set_page_config(page_title="사진 인물 선택 블러 에디터 (AI + 수동)", layout="wide")

st.title("📸 사진 인물 선택 블러 에디터 (AI + 수동 보정)")
st.write("AI가 놓친 부분은 직접 칠해서 살릴 수 있습니다.")

# 모델 로드
@st.cache_resource
def load_model():
    return YOLO("yolov8m-seg.pt")

try:
    with st.spinner("AI 모델 로딩 중..."):
        model = load_model()
except Exception as e:
    st.error(f"모델 로드 중 오류 발생: {e}")
    st.stop()

# 1. 사진 업로드
uploaded_file = st.file_uploader("사진 업로드 (jpg, png, jpeg)", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    # 화질 개선
    use_enhance = st.checkbox("화질 개선 및 대비 향상 적용", value=True)
    if use_enhance:
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.5)
    
    img_array = np.array(image)
    h, w, _ = img_array.shape

    # 2. 객체 탐지 수행
    results = model(img_array, classes=[0], conf=0.1, iou=0.85, retina_masks=True)
    result = results[0]
    
    detected_objects = []
    masks = []
    boxes_info = []
    
    if result.masks is not None:
        masks_data = result.masks.data.cpu().numpy()
        boxes = result.boxes
        
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            if cls_id == 0:
                cls_name = "Person"
                conf = float(box.conf[0])
                mask = masks_data[i]
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h))
                masks.append(mask)
                detected_objects.append(f"ID {i}")
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes_info.append((x1, y1, x2, y2))
    
    # 3. UI 구성
    col1, col2 = st.columns([2, 1])

    with col2:
        st.subheader("🛠️ 편집 도구")
        
        blur_strength = st.slider("블러 강도", 1, 99, 15, step=2)
        if blur_strength % 2 == 0: blur_strength += 1
        
        st.markdown("---")
        st.write("### 1. AI 선택 (인물 확인)")
        
        selected_ids = []
        if detected_objects:
            st.write("블러에서 제외할 인물을 선택하세요:")
            thumb_cols = st.columns(3)
            for idx, (obj_name, box_coord) in enumerate(zip(detected_objects, boxes_info)):
                x1, y1, x2, y2 = box_coord
                margin = 10
                x1_c = max(0, x1 - margin)
                y1_c = max(0, y1 - margin)
                x2_c = min(w, x2 + margin)
                y2_c = min(h, y2 + margin)
                crop_img = img_array[y1_c:y2_c, x1_c:x2_c]
                
                with thumb_cols[idx % 3]:
                    st.image(crop_img, width=80)
                    if st.checkbox(f"{obj_name}", key=f"chk_{idx}"):
                        selected_ids.append(idx)
        else:
            st.warning("탐지된 인물이 없습니다.")

        st.markdown("---")
        st.write("### 2. 수동 보정 (그리기)")
        drawing_mode = st.radio("도구 선택", ("AI 결과만 보기", "추가하기 (그리기)", "지우기"))
        stroke_width = st.slider("브러시 크기", 1, 50, 20)
        st.info("왼쪽 이미지 위에 마우스로 칠하면 해당 영역이 블러에서 제외됩니다.")

    # 4. 캔버스 및 시각화
    with col1:
        st.subheader("작업 공간")
        
        # 배경 이미지 생성
        bg_image_array = img_array.copy()
        
        # AI 마스크 시각화
        ai_mask_overlay = np.zeros((h, w), dtype=np.uint8)
        if masks and selected_ids:
            for idx in selected_ids:
                if idx < len(masks):
                    ai_mask_overlay = np.maximum(ai_mask_overlay, (masks[idx] > 0.5).astype(np.uint8))
        
        if np.max(ai_mask_overlay) > 0:
            green_layer = np.zeros_like(bg_image_array)
            green_layer[:, :] = [0, 255, 0]
            mask_bool = ai_mask_overlay > 0
            bg_image_array[mask_bool] = cv2.addWeighted(bg_image_array[mask_bool], 0.7, green_layer[mask_bool], 0.3, 0)

        # 박스 및 ID 그리기
        if boxes_info:
            for idx, (x1, y1, x2, y2) in enumerate(boxes_info):
                color = (255, 0, 0)
                if idx in selected_ids:
                    color = (0, 255, 0)
                
                cv2.rectangle(bg_image_array, (x1, y1), (x2, y2), color, 2)
                
                label = f"ID {idx}"
                (w_text, h_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(bg_image_array, (x1, y1 - h_text - 5), (x1 + w_text + 5, y1), color, -1)
                cv2.putText(bg_image_array, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 캔버스 크기 조정 (700 -> 900으로 확대)
        canvas_width = 900
        ratio = canvas_width / w
        canvas_height = int(h * ratio)
        
        bg_image_resized = cv2.resize(bg_image_array, (canvas_width, canvas_height))
        bg_pil = Image.fromarray(bg_image_resized)

        # 모드 설정
        if drawing_mode == "추가하기 (그리기)":
            stroke_color = "rgba(0, 255, 0, 0.5)"
            mode = "freedraw"
        elif drawing_mode == "지우기":
            stroke_color = "rgba(255, 0, 0, 0.5)"
            mode = "freedraw"
        else:
            stroke_color = "rgba(0, 0, 0, 0)"
            mode = "transform"

        st.image(bg_pil, caption="작업 기준 이미지 (박스 포함)", width=canvas_width)
        
        st.caption("👇 아래 빈 공간에 위 사진을 참고하여 그리세요.")
        
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_image=None,
            update_streamlit=True,
            height=canvas_height,
            width=canvas_width,
            drawing_mode=mode,
            key="canvas",
        )

    # 5. 최종 결과 합성
    final_mask = np.zeros((h, w), dtype=np.float32)
    
    if masks and selected_ids:
        for idx in selected_ids:
            if idx < len(masks):
                final_mask = np.maximum(final_mask, masks[idx])
    
    final_mask = (final_mask > 0.5).astype(np.float32)

    if canvas_result.image_data is not None:
        drawn_image = canvas_result.image_data
        if drawn_image.shape[:2] != (h, w):
            drawn_image = cv2.resize(drawn_image, (w, h))
        added_mask = (drawn_image[:, :, 1] > 50).astype(np.float32)
        removed_mask = (drawn_image[:, :, 0] > 50).astype(np.float32)
        final_mask = np.maximum(final_mask, added_mask)
        final_mask = np.clip(final_mask - removed_mask, 0, 1)

    blurred_bg = cv2.GaussianBlur(img_array, (blur_strength, blur_strength), 0)
    
    softness = 15
    k_soft = softness * 2 + 1
    alpha_mask = cv2.GaussianBlur(final_mask, (k_soft, k_soft), 0)
    alpha_mask_3c = np.dstack([alpha_mask] * 3)
    
    final_image = (img_array.astype(np.float32) * alpha_mask_3c + 
                   blurred_bg.astype(np.float32) * (1.0 - alpha_mask_3c))
    final_image = np.clip(final_image, 0, 255).astype(np.uint8)

    # 최종 결과를 컬럼 밖으로 빼서 크게 표시
    st.markdown("---")
    st.subheader("🎉 최종 결과 확인")
    
    _, mid_col, _ = st.columns([1, 8, 1])
    with mid_col:
        st.image(final_image, caption="최종 결과", use_container_width=True)

        result_pil = Image.fromarray(final_image)
        buf = io.BytesIO()
        result_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="📥 결과 사진 다운로드 (고화질)",
            data=byte_im,
            file_name="hybrid_blur_photo.png",
            mime="image/png",
            use_container_width=True
        )
