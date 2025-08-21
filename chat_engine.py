import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict
import re 
import nltk 
from textblob import TextBlob
from collections import Counter
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SimpleChatEngine:
    def __init__(self):
        self.knowledge_base = []
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1  # Allow single occurrence terms
        )
        self.tfidf_matrix = None
        self.is_fitted = False
        # Store original full content for summarization
        self.full_content = []
        
        # Initialize logging
        logging.basicConfig(level=logging.INFO)
    
    def add_scraped_content(self, scraped_data: List[Dict]):
        """Add scraped content to knowledge base"""
        try:
            for data in scraped_data:
                if data.get('success', False) and data.get('content'):
                    content = str(data['content']).strip()
                    title = str(data.get('title', 'Untitled'))
                    url = str(data.get('url', ''))
                    
                    if len(content) > 20:  # Only add meaningful content
                        # Store full content for summarization
                        self.full_content.append({
                            'text': content,
                            'source': url,
                            'title': title
                        })
                        
                        # Split content into chunks for search
                        chunks = self.chunk_text(content, max_length=500)
                        
                        for chunk in chunks:
                            if len(chunk.strip()) > 50:  # Only add meaningful chunks
                                self.knowledge_base.append({
                                    'text': chunk,
                                    'source': url,
                                    'title': title
                                })
            
            # Create TF-IDF vectors
            if self.knowledge_base:
                self.create_search_index()
                logging.info(f"Knowledge base updated. Total chunks: {len(self.knowledge_base)}")
            
        except Exception as e:
            logging.error(f"Error adding scraped content: {str(e)}")
    
    def chunk_text(self, text: str, max_length: int = 500) -> List[str]:
        """Split text into smaller, searchable chunks"""
        try:
            text = str(text).strip()
            if not text:
                return []
                
            # Clean text
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
            
            # Try sentence tokenization first
            try:
                sentences = nltk.sent_tokenize(text)
            except:
                # Fallback to simple splitting
                sentences = re.split(r'[.!?]+', text)
                sentences = [s.strip() for s in sentences if s.strip()]
            
            chunks = []
            current_chunk = ""
            
            for sentence in sentences:
                sentence = str(sentence).strip()
                
                # Skip very short or empty sentences
                if len(sentence) < 10:
                    continue
                    
                # If adding this sentence would exceed max_length, save current chunk
                if len(current_chunk) + len(sentence) + 1 > max_length:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence + " "
                else:
                    current_chunk += sentence + " "
            
            # Add remaining chunk
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            
            # Filter out very short chunks
            return [chunk for chunk in chunks if len(chunk) > 50]
            
        except Exception as e:
            logging.error(f"Error chunking text: {str(e)}")
            return [text[:max_length]] if text else []
    
    def create_search_index(self):
        """Create TF-IDF search index"""
        try:
            if not self.knowledge_base:
                self.is_fitted = False
                return
            
            texts = [str(item['text']) for item in self.knowledge_base]
            
            # Filter out empty texts
            texts = [t for t in texts if t.strip()]
            
            if not texts:
                self.is_fitted = False
                return
            
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            self.is_fitted = True
            logging.info(f"Search index created successfully with {len(texts)} documents")
            
        except Exception as e:
            logging.error(f"Error creating search index: {str(e)}")
            self.is_fitted = False
    
    def search_knowledge_base(self, query: str, top_k: int = 5) -> List[str]:
        """Search for relevant information in knowledge base"""
        try:
            if not self.is_fitted or not self.knowledge_base:
                logging.warning("Knowledge base not ready for search")
                return []
            
            if not query or not str(query).strip():
                return []
            
            # Transform query
            query_vector = self.vectorizer.transform([str(query)])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
            
            # Get top results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                if (idx < len(self.knowledge_base) and 
                    similarities[idx] > 0.05):  # Lower threshold for better recall
                    results.append(str(self.knowledge_base[idx]['text']))
            
            # If no results with similarity, try keyword matching
            if not results:
                results = self._fallback_keyword_search(query, top_k)
            
            logging.info(f"Search returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logging.error(f"Search error: {str(e)}")
            return self._fallback_keyword_search(query, top_k)
    
    def _fallback_keyword_search(self, query: str, top_k: int = 3) -> List[str]:
        """Fallback keyword-based search"""
        try:
            query_words = str(query).lower().split()
            results = []
            
            for item in self.knowledge_base:
                text = str(item['text']).lower()
                matches = sum(1 for word in query_words if word in text)
                
                if matches > 0:
                    results.append((matches, item['text']))
            
            # Sort by match count and return top results
            results.sort(key=lambda x: x[0], reverse=True)
            return [text for _, text in results[:top_k]]
            
        except Exception as e:
            logging.error(f"Fallback search error: {str(e)}")
            return []
    
    def generate_comprehensive_summary(self) -> str:
        """Generate a DETAILED comprehensive summary of all content"""
        try:
            if not self.full_content:
                return "❌ **No content available to summarize.** Please scrape some websites first."
            
            # Combine all content
            all_text = ""
            sources = []
            
            for content in self.full_content:
                content_text = str(content.get('text', '')).strip()
                content_title = str(content.get('title', 'Unknown'))
                content_source = str(content.get('source', 'Unknown'))
                
                if content_text:
                    all_text += content_text + " "
                    sources.append({
                        'title': content_title,
                        'source': content_source,
                        'length': len(content_text)
                    })
            
            # Clean text
            all_text = re.sub(r'\s+', ' ', all_text).strip()
            
            if not all_text or len(all_text) < 50:
                return "❌ **Insufficient text content found to summarize.**"
            
            # Generate DETAILED summary
            summary_parts = []
            
            summary_parts.append("# 📋 **Comprehensive Content Summary**\n")
            
            # Add sources with details
            summary_parts.append("## 🌐 **Sources Analyzed:**")
            for i, source in enumerate(sources, 1):
                summary_parts.append(f"**{i}.** {source['title']}")
                summary_parts.append(f"   📍 *{source['source']}*")
                summary_parts.append(f"   📊 *Content: {source['length']:,} characters*\n")
            
            # Extract key points
            key_points = self.extract_detailed_key_points(all_text)
            if key_points:
                summary_parts.append("## 🔍 **Key Points:**")
                for i, point in enumerate(key_points, 1):
                    summary_parts.append(f"**{i}.** {point}\n")
            
            # Extract important sections
            important_sections = self.extract_important_sections(all_text)
            if important_sections:
                summary_parts.append("## 📖 **Main Content Sections:**")
                for i, section in enumerate(important_sections, 1):
                    summary_parts.append(f"### **Section {i}:**")
                    summary_parts.append(f"{section}\n")
            
            # Extract facts and statistics
            facts = self.extract_facts_and_stats(all_text)
            if facts:
                summary_parts.append("## 📊 **Key Facts & Statistics:**")
                for i, fact in enumerate(facts, 1):
                    summary_parts.append(f"**{i}.** {fact}")
                summary_parts.append("")
            
            # Extract topics
            topics = self.extract_detailed_topics(all_text)
            if topics:
                summary_parts.append("## 🏷️ **Main Topics Covered:**")
                for topic in topics:
                    summary_parts.append(f"• **{str(topic).title()}**")
                summary_parts.append("")
            
            # Add conclusion
            conclusion = self.generate_conclusion(all_text)
            summary_parts.append("## 🎯 **Summary Conclusion:**")
            summary_parts.append(f"{conclusion}\n")
            
            # Add statistics
            summary_parts.append("## 📈 **Content Analysis:**")
            summary_parts.append(f"• **Total Sources:** {len(self.full_content)}")
            summary_parts.append(f"• **Total Words:** {len(all_text.split()):,}")
            summary_parts.append(f"• **Total Characters:** {len(all_text):,}")
            summary_parts.append(f"• **Content Chunks:** {len(self.knowledge_base)}")
            
            try:
                sentences_count = len(nltk.sent_tokenize(all_text))
            except:
                sentences_count = len([s for s in re.split(r'[.!?]+', all_text) if s.strip()])
            
            summary_parts.append(f"• **Sentences:** {sentences_count:,}")
            if len(self.full_content) > 0:
                summary_parts.append(f"• **Average Source Length:** {len(all_text) // len(self.full_content):,} chars")
            
            return "\n".join(summary_parts)
            
        except Exception as e:
            logging.error(f"Error generating summary: {str(e)}")
            return f"❌ **Error creating summary:** {str(e)}"
    
    def extract_detailed_key_points(self, text: str, max_points: int = 8) -> List[str]:
        """Extract MORE detailed key points"""
        try:
            text = str(text).strip()
            if not text:
                return []
            
            try:
                sentences = nltk.sent_tokenize(text)
            except:
                sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
            
            # Filter good sentences
            good_sentences = []
            for sentence in sentences:
                sentence = str(sentence).strip()
                word_count = len(sentence.split())
                
                # More inclusive criteria
                if (8 <= word_count <= 50 and 
                    not sentence.lower().startswith(('click', 'see', 'visit', 'copyright', 'privacy'))):
                    good_sentences.append(sentence)
            
            # Score sentences for importance
            scored_sentences = []
            important_words = ['important', 'significant', 'key', 'main', 'primary', 'essential', 'major', 'critical', 'fundamental', 'notable', 'crucial', 'vital']
            
            for sentence in good_sentences[:25]:
                score = len(sentence.split())  # Base score
                words = sentence.lower().split()
                
                # Bonus for important words
                for word in words:
                    if word in important_words:
                        score += 10
                
                # Bonus for numbers
                if re.search(r'\b\d+', sentence):
                    score += 5
                
                # Bonus for proper nouns
                caps_words = [w for w in sentence.split() if w[0].isupper() and len(w) > 2]
                score += len(caps_words) * 2
                
                scored_sentences.append((score, sentence))
            
            # Sort and return top sentences
            scored_sentences.sort(key=lambda x: x[0], reverse=True)
            return [sent[1] for sent in scored_sentences[:max_points]]
            
        except Exception as e:
            logging.error(f"Error extracting key points: {str(e)}")
            return []
    
    def extract_important_sections(self, text: str, max_sections: int = 4) -> List[str]:
        """Extract important content sections"""
        try:
            text = str(text).strip()
            if not text:
                return []
            
            # Split into paragraphs
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 100]
            
            if not paragraphs:
                # Fallback: group sentences
                try:
                    sentences = nltk.sent_tokenize(text)
                except:
                    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
                
                paragraphs = []
                current_para = ""
                
                for i, sentence in enumerate(sentences):
                    current_para += sentence + " "
                    if i % 3 == 2:  # Group every 3 sentences
                        if current_para.strip():
                            paragraphs.append(current_para.strip())
                        current_para = ""
                
                if current_para.strip():
                    paragraphs.append(current_para.strip())
            
            # Score paragraphs
            scored_paras = []
            for para in paragraphs[:15]:
                score = len(para.split())  # Base score
                
                # Bonus for transition words
                if any(word in para.lower() for word in ['therefore', 'because', 'important', 'significant', 'however', 'furthermore']):
                    score += 20
                
                scored_paras.append((score, para))
            
            # Sort and return top sections
            scored_paras.sort(key=lambda x: x[0], reverse=True)
            result = []
            for para in scored_paras[:max_sections]:
                text_content = para[1]
                if len(text_content) > 500:
                    text_content = text_content[:500] + "..."
                result.append(text_content)
            
            return result
            
        except Exception as e:
            logging.error(f"Error extracting sections: {str(e)}")
            return []
    
    def extract_facts_and_stats(self, text: str) -> List[str]:
        """Extract facts with numbers and statistics"""
        try:
            try:
                sentences = nltk.sent_tokenize(str(text))
            except:
                sentences = [s.strip() for s in re.split(r'[.!?]+', str(text)) if s.strip()]
            
            fact_sentences = []
            
            # Patterns for numbers and statistics
            number_patterns = [
                r'\b\d+(?:,\d+)*(?:\.\d+)?(?:%|percent|million|billion|thousand|years?|months?|days?|dollars?|\$)\b',
                r'\b(?:over|more than|less than|approximately|about|around)\s+\d+',
                r'\b\d+(?:,\d+)*\s+(?:people|users|countries|percent|years|days|times)\b'
            ]
            
            for sentence in sentences:
                sentence = str(sentence).strip()
                word_count = len(sentence.split())
                
                if (10 <= word_count <= 40 and
                    any(re.search(pattern, sentence, re.IGNORECASE) for pattern in number_patterns)):
                    fact_sentences.append(sentence)
            
            return fact_sentences[:6]
            
        except Exception as e:
            logging.error(f"Error extracting facts: {str(e)}")
            return []
    
    def extract_detailed_topics(self, text: str) -> List[str]:
        """Extract detailed topics"""
        try:
            text_sample = str(text)[:8000] if len(text) > 8000 else str(text)
            
            # Find capitalized phrases
            topic_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            topics = re.findall(topic_pattern, text_sample)
            
            # Count frequency
            topic_counts = Counter(topics)
            
            # Filter good topics
            good_topics = []
            skip_words = {'the', 'this', 'that', 'web page', 'home page', 'privacy policy'}
            
            for topic, count in topic_counts.most_common(20):
                if (2 <= len(topic.split()) <= 4 and 
                    len(topic) > 4 and 
                    count >= 2 and
                    topic.lower() not in skip_words):
                    good_topics.append(topic)
            
            return good_topics[:10]
            
        except Exception as e:
            logging.error(f"Error extracting topics: {str(e)}")
            return []
    
    def generate_conclusion(self, text: str) -> str:
        """Generate a conclusion paragraph"""
        try:
            try:
                sentences = nltk.sent_tokenize(str(text))
            except:
                sentences = [s.strip() for s in re.split(r'[.!?]+', str(text)) if s.strip()]
            
            conclusion_indicators = ['in conclusion', 'to conclude', 'finally', 'in summary', 'overall', 'therefore', 'thus', 'consequently']
            
            concluding_sentences = []
            for sentence in sentences:
                if any(indicator in sentence.lower() for indicator in conclusion_indicators):
                    concluding_sentences.append(sentence.strip())
            
            if concluding_sentences:
                return " ".join(concluding_sentences[:2])
            else:
                # Generate basic conclusion
                word_count = len(text.split())
                source_count = len(self.full_content)
                return f"This comprehensive analysis covers {word_count:,} words from {source_count} source{'s' if source_count != 1 else ''}, providing detailed insights into the main topics and key information."
                
        except Exception as e:
            logging.error(f"Error generating conclusion: {str(e)}")
            return "Content analysis completed successfully."
    
    def generate_response(self, user_query: str, context: List[str]) -> str:
        """Generate response to user queries"""
        try:
            if not user_query or not str(user_query).strip():
                return "❓ **Please ask a question about the scraped content.**"
            
            # Check if this is a summarization request
            query_lower = str(user_query).lower().strip()
            summarization_keywords = ['summary', 'summarize', 'overview', 'main points', 'key points', 'comprehensive summary']
            
            # Only trigger summary for specific summary requests
            if (any(keyword in query_lower for keyword in summarization_keywords) and
                len(query_lower.split()) <= 10):
                return self.generate_comprehensive_summary()
            
            # Regular Q&A response
            if not context:
                return """🤔 **No relevant information found for your question!**
                
**Suggestions:**
• Make sure you've scraped relevant websites
• Try rephrasing your question with different keywords
• Ask more general questions about the content
• Check if your question relates to the scraped material

**Example questions:**
• "What is the main topic?"
• "Tell me about [specific topic]"
• "What are the key points?"
"""
            
            # Generate answer from context
            response_parts = []
            response_parts.append(f"## 🤖 **Answer to:** *{user_query}*\n")
            
            # Combine and analyze context
            combined_text = " ".join([str(c) for c in context if c])
            
            if not combined_text.strip():
                return "❌ **No relevant content found to answer your question.**"
            
            # Extract relevant information
            relevant_info = self._extract_relevant_answer(user_query, combined_text)
            
            response_parts.append("### 📝 **Based on the scraped content:**\n")
            response_parts.append(relevant_info)
            
            # Add source info
            response_parts.append(f"\n---")
            response_parts.append(f"*💡 Answer generated from {len(context)} relevant content sections*")
            
            return "\n".join(response_parts)
            
        except Exception as e:
            logging.error(f"Error generating response: {str(e)}")
            return f"❌ **Error generating response:** {str(e)}\n\nPlease try rephrasing your question."
    
    def _extract_relevant_answer(self, query: str, text: str) -> str:
        """Extract relevant answer from text based on query"""
        try:
            query_words = set(str(query).lower().split())
            query_words = {w for w in query_words if len(w) > 2}  # Filter short words
            
            try:
                sentences = nltk.sent_tokenize(text)
            except:
                sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
            
            # Find relevant sentences
            relevant_sentences = []
            
            for sentence in sentences:
                sentence_words = set(sentence.lower().split())
                overlap = len(query_words.intersection(sentence_words))
                
                if overlap > 0:
                    relevant_sentences.append((overlap, sentence.strip()))
            
            if relevant_sentences:
                # Sort by relevance and return top sentences
                relevant_sentences.sort(key=lambda x: x[0], reverse=True)
                
                answer_parts = []
                for i, (score, sentence) in enumerate(relevant_sentences[:4], 1):
                    if len(sentence) > 20:  # Only meaningful sentences
                        answer_parts.append(f"**{i}.** {sentence}")
                
                return "\n\n".join(answer_parts) if answer_parts else text[:800] + "..."
            else:
                # Return beginning of text if no specific matches
                return text[:800] + ("..." if len(text) > 800 else "")
                
        except Exception as e:
            logging.error(f"Error extracting answer: {str(e)}")
            return text[:500] + "..." if len(text) > 500 else text

# Create alias for compatibility
ChatEngine = SimpleChatEngine
