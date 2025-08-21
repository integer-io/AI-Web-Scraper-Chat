import streamlit as st
from scraper import WebScraper
from chat_engine import SimpleChatEngine
import time

# Page configuration
st.set_page_config(
    page_title="AI Web Scraper Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stats-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 0.75rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_engine' not in st.session_state:
    with st.spinner("🔄 Initializing AI engine..."):
        st.session_state.chat_engine = SimpleChatEngine()
        
if 'scraper' not in st.session_state:
    st.session_state.scraper = WebScraper()
    
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant", 
            "content": """
            👋 **Welcome to AI Web Scraper Chat!**
            
            **How to get started:**
            1. 🕷️ Enter a URL in the sidebar to scrape content
            2. 💬 Ask me questions about the scraped content
            3. 🧠 I'll provide intelligent answers based on the data
            
            **Try scraping:**
            - Wikipedia articles
            - News websites
            - Blog posts
            - Documentation sites
            """
        }
    ]
    
if 'scraped_urls' not in st.session_state:
    st.session_state.scraped_urls = set()

# SINGLE EXECUTION CONTROL - PREVENT ALL LOOPS
if 'summary_executed' not in st.session_state:
    st.session_state.summary_executed = False

if 'processing' not in st.session_state:
    st.session_state.processing = False

def generate_chat_response(prompt):
    """Generate chat response"""
    try:
        context = st.session_state.chat_engine.search_knowledge_base(prompt)
        response = st.session_state.chat_engine.generate_response(prompt, context)
        return response
    except Exception as e:
        return f"❌ **Error:** {str(e)}"

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 AI Web Scraper Chat</h1>', unsafe_allow_html=True)
    
    # Sidebar for web scraping
    with st.sidebar:
        st.header("🕷️ Web Scraping Control Panel")
        
        # Single URL input
        st.subheader("📄 Single URL")
        url_input = st.text_input(
            "Enter URL to scrape:", 
            placeholder="https://en.wikipedia.org/wiki/Python_(programming_language)"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🚀 Scrape URL", type="primary", use_container_width=True):
                if url_input:
                    with st.spinner("🔄 Scraping content..."):
                        result = st.session_state.scraper.scrape_url(url_input)
                        
                        if result['success']:
                            st.session_state.chat_engine.add_scraped_content([result])
                            st.session_state.scraped_urls.add(url_input)
                            st.session_state.summary_executed = False  # Allow new summary
                            st.success(f"✅ Successfully scraped!")
                            st.info(f"📰 **Title:** {result['title']}")
                            st.info(f"📊 **Content Length:** {len(result['content'])} chars")
                        else:
                            st.error(f"❌ **Error:** {result['error']}")
                else:
                    st.warning("⚠️ Please enter a URL first!")
        
        with col2:
            if st.button("🧪 Try Example", use_container_width=True):
                example_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
                with st.spinner("🔄 Scraping example..."):
                    result = st.session_state.scraper.scrape_url(example_url)
                    if result['success']:
                        st.session_state.chat_engine.add_scraped_content([result])
                        st.session_state.scraped_urls.add(example_url)
                        st.session_state.summary_executed = False  # Allow new summary
                        st.success("✅ Example scraped!")
        
        st.markdown("---")
        
        # Batch URL input
        st.subheader("📝 Batch Processing")
        urls_text = st.text_area(
            "Enter multiple URLs (one per line):",
            height=100,
            placeholder="https://example1.com\nhttps://example2.com\nhttps://example3.com"
        )
        
        if st.button("⚡ Scrape All URLs", use_container_width=True):
            if urls_text.strip():
                urls = [url.strip() for url in urls_text.split('\n') if url.strip()]
                
                if urls:
                    progress_container = st.container()
                    with progress_container:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                    results = []
                    successful_count = 0
                    
                    for i, url in enumerate(urls):
                        status_text.text(f"🔄 Scraping {i+1}/{len(urls)}: {url[:50]}...")
                        
                        result = st.session_state.scraper.scrape_url(url)
                        results.append(result)
                        
                        if result['success']:
                            successful_count += 1
                            st.session_state.scraped_urls.add(url)
                        
                        progress_bar.progress((i + 1) / len(urls))
                        time.sleep(0.5)
                    
                    # Add successful results to chat engine
                    successful_results = [r for r in results if r['success']]
                    if successful_results:
                        st.session_state.chat_engine.add_scraped_content(successful_results)
                        st.session_state.summary_executed = False  # Allow new summary
                    
                    # Show final results
                    status_text.empty()
                    if successful_count > 0:
                        st.success(f"✅ Successfully scraped {successful_count}/{len(urls)} URLs")
                    else:
                        st.error("❌ No URLs were successfully scraped")
                    
                    # Show details
                    with st.expander("📊 Detailed Results"):
                        for result in results:
                            if result['success']:
                                st.write(f"✅ {result['url']} - {result['title']}")
                            else:
                                st.write(f"❌ {result['url']} - {result['error']}")
            else:
                st.warning("⚠️ Please enter some URLs first!")
        
        st.markdown("---")
        
        # Knowledge base status
        if st.session_state.scraped_urls:
            st.subheader("📚 Knowledge Base")
            st.markdown('<div class="stats-container">', unsafe_allow_html=True)
            
            kb_size = len(st.session_state.chat_engine.knowledge_base)
            st.metric("📄 Content Chunks", kb_size)
            st.metric("🌐 Scraped URLs", len(st.session_state.scraped_urls))
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Show recent URLs
            st.write("**Recent URLs:**")
            recent_urls = list(st.session_state.scraped_urls)[-3:]
            for url in recent_urls:
                st.write(f"• {url[:60]}..." if len(url) > 60 else f"• {url}")
            
            # Clear knowledge base
            if st.button("🗑️ Clear All Data", type="secondary", use_container_width=True):
                st.session_state.chat_engine = SimpleChatEngine()
                st.session_state.scraped_urls.clear()
                st.session_state.summary_executed = False
                st.session_state.processing = False
                st.success("🧹 Knowledge base cleared!")
                st.rerun()

    # Main chat interface
    st.header("💬 Chat with Your Scraped Content")
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("💭 Ask me anything about the scraped content..."):
        # Reset summary flag for new conversations
        st.session_state.summary_executed = False
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            if not st.session_state.scraped_urls:
                response = """
                🤔 **No content available yet!**
                
                Please scrape some websites first using the sidebar, then ask your questions.
                
                **Quick start:**
                1. Enter a URL in the sidebar
                2. Click "🚀 Scrape URL"  
                3. Come back and ask your question!
                """
            else:
                with st.spinner("🤔 Thinking..."):
                    response = generate_chat_response(prompt)
            
            st.markdown(response)
        
        # Add assistant response
        st.session_state.messages.append({"role": "assistant", "content": response})
    
    # FIXED SUMMARIZE BUTTON - NO LOOPS, ONE TIME EXECUTION
    if st.session_state.scraped_urls:
        st.markdown("### 🎯 Quick Action")
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            # Show different button based on state
            if st.session_state.summary_executed:
                # After summary is done, show reset button
                if st.button("🔄 New Summary", 
                           use_container_width=True, 
                           type="secondary",
                           key="new_summary_btn"):
                    st.session_state.summary_executed = False
                    st.session_state.processing = False
                    st.success("✅ Ready for new summary!")
                    time.sleep(1)
                    st.rerun()
            
            elif st.session_state.processing:
                # Show processing state
                st.button("⏳ Generating Summary...", 
                         use_container_width=True, 
                         disabled=True,
                         key="processing_btn")
                
            else:
                # Show main summarize button - ONLY WHEN NOT EXECUTED
                if st.button("📋 Generate Summary", 
                           use_container_width=True, 
                           type="primary",
                           key="main_summary_btn"):
                    
                    # IMMEDIATELY set flags to prevent re-execution
                    st.session_state.processing = True
                    st.rerun()  # Refresh to show processing state
    
    # EXECUTE SUMMARY ONLY ONCE
    if (st.session_state.processing and 
        not st.session_state.summary_executed and 
        st.session_state.scraped_urls):
        
        # Add user message
        st.session_state.messages.append({
            "role": "user", 
            "content": "📋 Generate comprehensive summary"
        })
        
        # Generate summary
        with st.spinner("🔄 Creating detailed summary..."):
            try:
                summary = st.session_state.chat_engine.generate_comprehensive_summary()
                
            except Exception as e:
                summary = f"❌ **Summary Error:** {str(e)}"
        
        # Add summary to messages
        st.session_state.messages.append({
            "role": "assistant", 
            "content": summary
        })
        
        # Mark as executed and stop processing
        st.session_state.summary_executed = True
        st.session_state.processing = False
        
        # Show completion message
        st.success("✅ Summary generated! Use 'New Summary' to generate another one.")
        time.sleep(2)
        st.rerun()

if __name__ == "__main__":
    main()
