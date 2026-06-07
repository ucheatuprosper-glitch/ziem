import streamlit as st
# Import your chatbot functions here (e.g., import openai or your custom code)

st.title("My Python Chatbot")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Type your message here..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # --- YOUR BOT LOGIC GOES HERE ---
    # Replace this with your actual bot response function
    bot_reply = f"Your bot received: {prompt}"
    # --------------------------------

    # Display bot response
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})