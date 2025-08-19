import gradio as gr

from RAGSystem import LocalRAGSystem


def host_on_gradio():
    with gr.Blocks() as chatbot_ui:
        local_rag = LocalRAGSystem()

        gr.Markdown("# PDF Chatbot Assistant")
        gr.Markdown(
            "This chatbot answers questions based on an uploaded PDF document.")

        file_output = gr.File(label="Upload PDF Document")
        upload_button = gr.Button("Upload and Process PDF")
        upload_status = gr.Textbox(label="Status")

        upload_button.click(
            fn=local_rag.load_pdf_start,
            inputs=file_output,
            outputs=upload_status,
        )

        gr.ChatInterface(
            fn=local_rag.chat,
            type="messages",
            chatbot=gr.Chatbot(
                height=400, show_copy_button=True, type="messages"),
            textbox=gr.Textbox(
                placeholder="Ask a question about the PDF...",
                container=False,
                scale=7
            ),
            title="PDF Chatbot",
            examples=[
                "What is the main topic of the document?",
                "Can you summarize the introduction?",
                "What are the key points in the conclusion?"
            ],
            css="footer{display:none !important}"
        )

    return chatbot_ui.launch(server_port=5000)


if __name__ == "__main__":

    host_on_gradio()
