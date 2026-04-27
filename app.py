import streamlit as st
from super_agent import create_agent

st.set_page_config(page_title="HoopsMind 系统", page_icon="🏀", layout="wide")

@st.cache_resource
def get_cached_agent():
    return create_agent()

agent_executor = get_cached_agent()

# (此处省略 CSS 部分，保持你之前完美的 custom_css 不变)
# st.markdown(custom_css, unsafe_allow_html=True)
# ...

if "chat_history" not in st.session_state:
    default_session = "会话 1"
    st.session_state.chat_history = {
        default_session: [{"role": "assistant", "content": "Boss，您好！球队最新数据已同步，请问今天需要评估哪位球员？"}]
    }
    st.session_state.current_session = default_session

with st.sidebar:
    st.markdown("<h3 style='color: #1E3A8A; font-weight: 900;'>⚙️ 系统控制台</h3>", unsafe_allow_html=True)
    
    # ==========================================
    # 🚀 新增：球队租户切换器 (Multi-Tenant Selector)
    # ==========================================
    st.markdown("**🏢 切换执教球队**")
    # 构建球队名与配置文件的映射字典
    team_mapping = {
        "洛杉矶湖人队": "lakers.md",
        "金州勇士队": "warriors.md"
    }
    selected_team = st.selectbox("请选择您当前管理的球队：", list(team_mapping.keys()))
    current_team_file = team_mapping[selected_team]
    st.divider()
    
    if st.button("➕ 新建评估会话", type="primary", use_container_width=True):
        new_session_id = f"会话 {len(st.session_state.chat_history) + 1}"
        st.session_state.chat_history[new_session_id] = [
            {"role": "assistant", "content": f"已开启 {new_session_id}。当前身份：{selected_team}总经理。"}
        ]
        st.session_state.current_session = new_session_id
        st.rerun()

    st.markdown("**📁 历史评估记录**")
    for session_name in list(st.session_state.chat_history.keys()):
        btn_type = "primary" if session_name == st.session_state.current_session else "secondary"
        if st.button(session_name, key=f"btn_{session_name}", type=btn_type, use_container_width=True):
            st.session_state.current_session = session_name
            st.rerun()

current_messages = st.session_state.chat_history[st.session_state.current_session]
for msg in current_messages:
    avatar_icon = "🧑‍💼" if msg["role"] == "user" else "🏀"
    with st.chat_message(msg["role"], avatar=avatar_icon):
        st.markdown(msg["content"])

# ==========================================
# 🚀 修改：动态上下文注入引擎 (Context Injection)
# ==========================================
if prompt := st.chat_input("输入检索或计算指令..."):
    
    # 1. 界面展示和历史记录里，只保留用户纯净的输入
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(prompt)
    st.session_state.chat_history[st.session_state.current_session].append({"role": "user", "content": prompt})

    # 2. 包装提示词：在底层将球队身份和对应的文件名强制传给大模型
    enhanced_prompt = f"【系统强管控上下文：你现在是 {selected_team} 的总经理助理。当你需要调用战术板工具时，必须强制读取文件名为 `{current_team_file}` 的文件。】\n\n用户原始指令：{prompt}"

    with st.chat_message("assistant", avatar="🏀"):
        with st.spinner("⚡ 资源已在内存就绪，正在秒级分析..."):
            # 3. 将加工过的高维 prompt 发给大模型
            response = agent_executor.invoke({"input": enhanced_prompt})
            answer = response["output"]
        
        st.markdown(answer)
        st.session_state.chat_history[st.session_state.current_session].append({"role": "assistant", "content": answer})