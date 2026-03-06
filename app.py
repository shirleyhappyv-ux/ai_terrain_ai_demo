import streamlit as st
import cv2
import numpy as np
from PIL import Image
import folium
from streamlit_folium import st_folium
from skimage.feature import canny

st.set_page_config(layout="wide")

st.title("AI地形要素自动识别系统（增强版Demo）")

uploaded = st.file_uploader("上传地图影像", type=["jpg","png","jpeg"])

show_river = st.sidebar.checkbox("河流",True)
show_ridge = st.sidebar.checkbox("山脊",True)
show_road = st.sidebar.checkbox("道路",True)
show_key = st.sidebar.checkbox("关键点",True)

if uploaded:

    image = Image.open(uploaded)
    img = np.array(image)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    st.subheader("AI识别中...")

    progress = st.progress(0)

    progress.progress(20)

    # 河流识别（颜色检测）
    lower_blue = np.array([0,0,100])
    upper_blue = np.array([120,120,255])

    river_mask = cv2.inRange(img,lower_blue,upper_blue)

    contours,_ = cv2.findContours(
        river_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    progress.progress(40)

    # 山脊识别
    edges = canny(gray, sigma=2)

    ridge = np.where(edges)

    progress.progress(60)

    # 道路识别
    edges2 = cv2.Canny(gray,50,150)

    lines = cv2.HoughLinesP(
        edges2,
        1,
        np.pi/180,
        threshold=100,
        minLineLength=80,
        maxLineGap=10
    )

    progress.progress(80)

    h,w = gray.shape

    key_points = [
        (h*0.3,w*0.3),
        (h*0.5,w*0.6),
        (h*0.2,w*0.8)
    ]

    progress.progress(100)

    st.success("识别完成")

    # 创建地图
    m = folium.Map(
        location=[30,110],
        zoom_start=4,
        tiles="OpenStreetMap"
    )

    # 河流
    if show_river:
        for cnt in contours:

            for p in cnt[::30]:

                y,x = p[0]

                folium.CircleMarker(
                    location=[30+y*0.0001,110+x*0.0001],
                    radius=1,
                    color="blue"
                ).add_to(m)

    # 山脊
    if show_ridge:

        for i in range(0,len(ridge[0]),50):

            y = ridge[0][i]
            x = ridge[1][i]

            folium.CircleMarker(
                location=[30+y*0.0001,110+x*0.0001],
                radius=1,
                color="red"
            ).add_to(m)

    # 道路
    if show_road and lines is not None:

        for l in lines:

            x1,y1,x2,y2 = l[0]

            folium.PolyLine(
                locations=[
                    [30+y1*0.0001,110+x1*0.0001],
                    [30+y2*0.0001,110+x2*0.0001]
                ],
                color="yellow",
                weight=3
            ).add_to(m)

    # 关键点
    if show_key:

        for p in key_points:

            folium.Marker(
                location=[30+p[0]*0.0001,110+p[1]*0.0001],
                icon=folium.Icon(color="red")
            ).add_to(m)

    st.subheader("地图自动标注识别结果")

    st_folium(m,width=1000,height=600)

    st.subheader("识别统计")

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("河流",len(contours))
    col2.metric("山脊",len(ridge[0]))
    col3.metric("道路",0 if lines is None else len(lines))
    col4.metric("关键点",len(key_points))

else:

    st.info("上传地图开始识别")
