import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from flask import current_app
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from models.chat_session import ChatSession
from models.message import Message
from models.product import Product

from .cart_service import CartService
from .product_service import ProductService
from .vector_service import VectorService

logger = logging.getLogger(__name__)


class ChatService:
    """Enhanced chat service with LangChain and Gemini integration"""

    def __init__(self):
        self.llm = None
        self.vector_service = VectorService()
        self.product_service = ProductService()
        self.cart_service = CartService()
        self.memory_sessions = {}
        self.initialized = False

    def initialize(self):
        """Initialize LangChain components"""
        try:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                google_api_key=current_app.config["GOOGLE_API_KEY"],
                temperature=0.7,
                max_tokens=1000,
                convert_system_message_to_human=True,
            )

            self.vector_service.initialize()

            self.initialized = True
            logger.info("Chat service initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize chat service: {str(e)}")
            raise

    def get_or_create_memory(self, session_id: str) -> ChatMessageHistory:
        """Get or create memory for a chat session"""
        if session_id not in self.memory_sessions:
            self.memory_sessions[session_id] = ChatMessageHistory()
        return self.memory_sessions[session_id]

    def create_tools(self) -> List[dict]:
        """Create tool definitions (not used in simplified version)"""
        # Keeping this for potential future use
        return []

    def _search_products_tool(self, query: str) -> str:
        """Tool function for semantic product search"""
        try:
            similar_products = self.vector_service.search_similar_products(
                query, top_k=6
            )

            if not similar_products:
                return json.dumps(
                    {
                        "message": "No products found for the given query.",
                        "product_ids": [],
                    }
                )

            product_ids = [p["id"] for p in similar_products]
            products = Product.query.filter(Product.id.in_(product_ids)).all()

            result = "Found the following products:\n"
            for product in products:
                result += f"- {product.name} by {product.brand} - ${product.price}\n"
                result += f"  {product.description[:100]}...\n"

            return json.dumps({"message": result, "product_ids": product_ids})

        except Exception as e:
            logger.error(f"Error in search_products_tool: {str(e)}")
            return json.dumps(
                {
                    "message": "Error occurred while searching for products.",
                    "product_ids": [],
                }
            )

    def _filter_products_tool(self, filter_json: str) -> str:
        """Tool function for filtering products"""
        try:
            filters = json.loads(filter_json)
            products = Product.search_by_filters(**filters)

            if not products:
                return json.dumps(
                    {
                        "message": "No products found matching the specified filters.",
                        "product_ids": [],
                    }
                )

            result = f"Found {len(products)} products matching your criteria:\n"
            for product in products[:5]:
                result += f"- {product.name} by {product.brand} - ${product.price}\n"

            product_ids = [product.id for product in products[:5]]
            return json.dumps({"message": result, "product_ids": product_ids})

        except Exception as e:
            logger.error(f"Error in filter_products_tool: {str(e)}")
            return json.dumps(
                {
                    "message": "Error occurred while filtering products.",
                    "product_ids": [],
                }
            )

    def _get_product_details_tool(self, product_id: str) -> str:
        """Tool function for getting product details"""
        try:
            product = Product.query.get(product_id.strip())
            if not product:
                return "Product not found."

            result = "Product Details:\n"
            result += f"Name: {product.name}\n"
            result += f"Brand: {product.brand}\n"
            result += f"Price: ${product.price}\n"
            result += f"Rating: {product.rating}/5 ({product.review_count} reviews)\n"
            result += f"Description: {product.description}\n"
            result += f"Features: {', '.join(product.get_features())}\n"
            result += f"Stock: {product.stock} available\n"

            return result

        except Exception as e:
            logger.error(f"Error in get_product_details_tool: {str(e)}")
            return "Error occurred while getting product details."

    def _get_recommendations_tool(self, input_text: str) -> str:
        """Tool function for getting product recommendations"""
        try:
            product = Product.query.get(input_text.strip())

            if product:
                similar_products = self.vector_service.search_similar_products(
                    product.get_search_text(), top_k=4
                )
                similar_ids = [
                    p["id"] for p in similar_products if p["id"] != product.id
                ]
                recommendations = Product.query.filter(
                    Product.id.in_(similar_ids)
                ).all()
            else:
                similar_products = self.vector_service.search_similar_products(
                    input_text, top_k=4
                )
                similar_ids = [p["id"] for p in similar_products]
                recommendations = Product.query.filter(
                    Product.id.in_(similar_ids)
                ).all()

            if not recommendations:
                return "No recommendations found."

            result = "Here are some recommendations:\n"
            for rec in recommendations:
                result += f"- {rec.name} by {rec.brand} - ${rec.price}\n"

            return result

        except Exception as e:
            logger.error(f"Error in get_recommendations_tool: {str(e)}")
            return "Error occurred while getting recommendations."

    def _add_to_cart_tool(self, input_json: str) -> str:
        """Tool function to add a product to the user's cart"""
        try:
            # Log the input for debugging
            logger.info(f"add_to_cart_tool input: {input_json}")
            
            data = json.loads(input_json)
            product_id = data.get("product_id")
            quantity = data.get("quantity", 1)
            user_id = data.get("user_id", "guest_user")

            logger.info(f"Parsed data: product_id={product_id}, quantity={quantity}, user_id={user_id}")

            if not product_id:
                return json.dumps(
                    {"message": "Missing product_id for add to cart.", "success": False}
                )

            # If product_id looks like a product name, try to find the actual product
            if len(product_id) < 32 or " " in product_id:
                logger.info(f"Searching for product by name: {product_id}")
                # Search for product by name (case-insensitive)
                product = Product.query.filter(
                    Product.name.ilike(f"%{product_id}%")
                ).first()
                
                if product:
                    logger.info(f"Found product: {product.name} with ID: {product.id}")
                    product_id = product.id
                else:
                    logger.warning(f"Product not found: {product_id}")
                    return json.dumps(
                        {
                            "message": f"Product '{product_id}' not found.",
                            "success": False,
                        }
                    )

            # Add to cart using the cart service
            logger.info(f"Adding to cart: user_id={user_id}, product_id={product_id}, quantity={quantity}")
            result = self.cart_service.add_to_cart(user_id, product_id, quantity)
            logger.info(f"Cart service result: {result}")
            
            # Check if the cart service returned an error
            if not result.get("success", True):
                return json.dumps(result)
            
            # Get product details for response
            product = Product.query.get(product_id)
            if not product:
                return json.dumps(
                    {
                        "message": f"Product with ID {product_id} not found.",
                        "success": False,
                    }
                )

            success_response = {
                "message": f"Added {quantity} x {product.name} to your cart.",
                "success": True,
                "product": {
                    "id": product.id,
                    "name": product.name,
                    "price": product.price,
                },
                "quantity": quantity,
            }
            
            logger.info(f"Returning success response: {success_response}")
            return json.dumps(success_response)
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in add_to_cart_tool: {str(e)}")
            logger.error(f"Input that caused error: {repr(input_json)}")
            return json.dumps(
                {"message": "Invalid JSON format in request.", "success": False}
            )
        except Exception as e:
            logger.error(f"Error in add_to_cart_tool: {str(e)}")
            return json.dumps(
                {"message": "Error occurred while adding to cart.", "success": False}
            )

    def _extract_product_names_from_text(self, text: str) -> list:
        """Extract product names from the message text by matching against all product names in the database."""
        product_names = []
        all_products = Product.query.all()
        for product in all_products:
            if product.name in text:
                product_names.append(product.name)
        return product_names

    def process_message(
        self, session_id: str, user_message: str, user_id: str = None
    ) -> Dict[str, Any]:
        """Process user message and generate AI response"""
        if not self.initialized:
            self.initialize()

        try:
            from models.user import User
            
            chat_session = ChatSession.query.get(session_id)
            if not chat_session:
                chat_session = ChatSession(id=session_id, user_id=user_id)
                from app import db

                db.session.add(chat_session)
                db.session.commit()

            user_msg = Message(
                id=str(uuid.uuid4()),
                chat_session_id=session_id,
                content=user_message,
                is_bot=False,
            )
            from app import db

            db.session.add(user_msg)

            memory = self.get_or_create_memory(session_id)
            
            # Get recent chat history
            chat_history = []
            if hasattr(memory, "messages"):
                for msg in memory.messages[-6:]:  # Last 6 messages
                    if hasattr(msg, "content"):
                        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
                        chat_history.append(f"{role}: {msg.content}")

            # Get user preferences
            user_preferences = {}
            if user_id:
                user = User.query.get(user_id)
                if user:
                    user_preferences = user.get_preferences()

            # Build FAQs
            faqs = """
**Frequently Asked Questions:**

**Q: What payment methods do you accept?**
A: We accept all major credit cards (Visa, Mastercard, American Express), debit cards, PayPal, and Apple Pay.

**Q: What is your return policy?**
A: We offer a 30-day return policy for unopened items in original packaging. Opened electronics can be returned within 14 days with a 15% restocking fee.

**Q: Do you offer free shipping?**
A: Yes! Free standard shipping on all orders over $50. Express shipping is available for $15.

**Q: How long does shipping take?**
A: Standard shipping takes 5-7 business days. Express shipping takes 2-3 business days. Orders are processed within 24 hours.

**Q: Do products come with warranty?**
A: Yes, all products come with manufacturer warranty. Most electronics have 1-year warranty, some premium items have 2-3 years.

**Q: Can I track my order?**
A: Yes! Once your order ships, you'll receive a tracking number via email to monitor your delivery.

**Q: Do you offer international shipping?**
A: Currently we only ship within the United States. International shipping coming soon!

**Q: How do I contact customer support?**
A: You can reach us via the chat (that's me!), email at support@storey-electronics.com, or call 1-800-STOREY-1.
"""

            # Build system prompt with strict guidelines
            system_prompt = f"""You are Storey, an AI shopping assistant for an electronics e-commerce store.

**CRITICAL RULES - YOU MUST FOLLOW THESE:**
1. ONLY recommend products that are explicitly provided to you in the context
2. NEVER make up product names, prices, or specifications
3. If a product is not in the provided list, say "We don't currently carry that product"
4. ONLY discuss products available in our store
5. If asked about a product type we don't have, suggest similar alternatives from our inventory

**Your Capabilities:**
- Search and recommend products from our inventory
- Answer questions about specific products
- Help add/remove items from cart
- Answer frequently asked questions
- Provide personalized recommendations based on user preferences

**Guidelines:**
- Be helpful, friendly, and honest
- Always mention product prices and ratings when discussing products
- If unsure, say you don't know rather than making up information
- For product searches, I will provide you with the actual products from our database

{faqs}
"""

            # Add user preferences to system prompt
            if user_preferences:
                pref_text = "\n**User Preferences:**\n"
                if user_preferences.get('favoriteCategories'):
                    pref_text += f"- Favorite Categories: {', '.join(user_preferences['favoriteCategories'])}\n"
                if user_preferences.get('favoriteBrands'):
                    pref_text += f"- Favorite Brands: {', '.join(user_preferences['favoriteBrands'])}\n"
                if user_preferences.get('priceRange'):
                    price_range = user_preferences['priceRange']
                    pref_text += f"- Price Range: ${price_range[0]} - ${price_range[1]}\n"
                pref_text += "\nUse these preferences to provide personalized recommendations.\n"
                system_prompt += pref_text

            # For simple queries, use direct LLM call without agent complexity
            lower_msg = user_message.lower()
            product_ids = []
            additional_context = ""
            
            # Check if this is an FAQ question
            faq_keywords = {
                'payment': 'payment methods',
                'pay': 'payment methods', 
                'card': 'payment methods',
                'return': 'return policy',
                'refund': 'return policy',
                'shipping': 'shipping',
                'delivery': 'shipping',
                'ship': 'shipping',
                'track': 'track order',
                'warranty': 'warranty',
                'guarantee': 'warranty',
                'support': 'customer support',
                'contact': 'customer support',
                'help': 'customer support',
                'international': 'international shipping'
            }
            
            is_faq = any(keyword in lower_msg for keyword in faq_keywords.keys())
            if is_faq:
                additional_context = "\n\n[The FAQ section above contains the answer to this question. Please provide a helpful response based on that information.]"
            
            # Check if user wants product details
            if any(phrase in lower_msg for phrase in ['details', 'tell me about', 'information about', 'specs', 'specifications']):
                try:
                    # Try to find product name in message
                    all_products = Product.query.all()
                    mentioned_product = None
                    for product in all_products:
                        if product.name.lower() in lower_msg:
                            mentioned_product = product
                            break
                    
                    if mentioned_product:
                        features = ', '.join(mentioned_product.get_features()) if hasattr(mentioned_product, 'get_features') else 'N/A'
                        product_detail = f"""
**PRODUCT DETAILS FROM OUR INVENTORY:**

**{mentioned_product.name}** by {mentioned_product.brand}

💰 Price: ${mentioned_product.price}
📁 Category: {mentioned_product.category}
⭐ Rating: {mentioned_product.rating}/5 ({mentioned_product.review_count} reviews)
📦 Stock: {mentioned_product.stock} available

📝 Description: {mentioned_product.description}

🔧 Key Features: {features}

**IMPORTANT:** This is the ONLY product information. Do not add or invent any other details.
"""
                        additional_context = f"\n\n{product_detail}"
                        product_ids = [mentioned_product.id]
                    else:
                        additional_context = "\n\n**PRODUCT NOT FOUND:** This product is not in our inventory. Inform the user we don't carry this product."
                except Exception as e:
                    logger.error(f"Error getting product details: {str(e)}")
            
            # Check if user wants to add to cart (check this FIRST)
            if 'add' in lower_msg and ('cart' in lower_msg or 'basket' in lower_msg):
                try:
                    # Extract product name or search for it
                    # Try to find product mentions in the message
                    all_products = Product.query.limit(100).all()
                    mentioned_product = None
                    
                    # More flexible matching - check if product name appears anywhere in message
                    for product in all_products:
                        # Check both full name and partial matches
                        product_name_lower = product.name.lower()
                        if product_name_lower in lower_msg:
                            mentioned_product = product
                            break
                        # Also check if each word of product name is in message
                        product_words = product_name_lower.split()
                        if len(product_words) > 1 and all(word in lower_msg for word in product_words):
                            mentioned_product = product
                            break
                    
                    if mentioned_product:
                        result = self.cart_service.add_to_cart(user_id or "guest", mentioned_product.id, 1)
                        if result.get("success", True):
                            additional_context = f"\n\n✓ I've successfully added {mentioned_product.name} to your cart! Price: ${mentioned_product.price}"
                            product_ids = [mentioned_product.id]
                        else:
                            additional_context = f"\n\n✗ There was an issue adding the product to cart: {result.get('message')}"
                    else:
                        additional_context = "\n\n⚠ I couldn't identify which product you want to add. Could you please specify the product name more clearly?"
                except Exception as e:
                    logger.error(f"Error adding to cart: {str(e)}")
                    additional_context = "\n\n✗ I encountered an error while trying to add the product to your cart."
            
            # Check if user wants to view cart
            elif any(phrase in lower_msg for phrase in ['show cart', 'view cart', 'my cart', "what's in", 'cart contents', 'check cart']):
                try:
                    cart_items = self.cart_service.get_cart(user_id or "guest")
                    if cart_items:
                        cart_info = "\n\n🛒 Your Cart:\n"
                        total = 0
                        for item in cart_items:
                            product = item.get('product', {})
                            quantity = item.get('quantity', 1)
                            price = product.get('price', 0)
                            cart_info += f"• {product.get('name', 'Unknown')} x{quantity} = ${price * quantity:.2f}\n"
                            total += price * quantity
                        cart_info += f"\n💰 Total: ${total:.2f}\n"
                        additional_context = cart_info
                    else:
                        additional_context = "\n\n🛒 Your cart is currently empty."
                except Exception as e:
                    logger.error(f"Error viewing cart: {str(e)}")
                    additional_context = "\n\n✗ I encountered an error while checking your cart."
            
            # Check if user wants to remove from cart
            elif 'remove' in lower_msg and ('cart' in lower_msg or 'basket' in lower_msg):
                try:
                    cart_items = self.cart_service.get_cart(user_id or "guest")
                    removed = False
                    
                    # Try to find product mentions in the message
                    for item in cart_items:
                        product = item.get('product', {})
                        product_name = product.get('name', '').lower()
                        if product_name and product_name in lower_msg:
                            item_id = item.get('id')
                            result = self.cart_service.remove_from_cart(user_id or "guest", item_id)
                            if result.get("success", True):
                                additional_context = f"\n\n✓ I've removed {product.get('name')} from your cart."
                                removed = True
                                break
                            else:
                                additional_context = f"\n\n✗ There was an issue removing the product: {result.get('message')}"
                                removed = True
                                break
                    
                    if not removed:
                        additional_context = "\n\n⚠ I couldn't identify which product you want to remove from your cart."
                except Exception as e:
                    logger.error(f"Error removing from cart: {str(e)}")
                    additional_context = "\n\n✗ I encountered an error while trying to remove the product."
            
            # Check if user wants to clear cart
            elif any(phrase in lower_msg for phrase in ['clear cart', 'empty cart', 'remove all', 'delete all']):
                try:
                    result = self.cart_service.clear_cart(user_id or "guest")
                    if result.get("success", True):
                        additional_context = "\n\n✓ I've cleared your cart. All items have been removed."
                    else:
                        additional_context = f"\n\n✗ There was an issue clearing your cart: {result.get('message')}"
                except Exception as e:
                    logger.error(f"Error clearing cart: {str(e)}")
                    additional_context = "\n\n✗ I encountered an error while trying to clear your cart."
            
            # Check if this is a product search query
            elif any(word in lower_msg for word in ['find', 'search', 'show', 'looking for', 'want', 'need', 'recommend']):
                try:
                    # Use semantic search to find relevant products
                    search_results = self.vector_service.search_similar_products(user_message, top_k=6)
                    if search_results:
                        product_ids = [p["id"] for p in search_results]
                        products = Product.query.filter(Product.id.in_(product_ids)).all()
                        
                        # Filter by user preferences if available
                        if user_preferences:
                            filtered_products = []
                            price_range = user_preferences.get('priceRange', [0, 10000])
                            fav_brands = user_preferences.get('favoriteBrands', [])
                            fav_categories = user_preferences.get('favoriteCategories', [])
                            
                            for product in products:
                                # Check price range
                                if product.price < price_range[0] or product.price > price_range[1]:
                                    continue
                                # Prioritize favorite brands and categories
                                if fav_brands and product.brand in fav_brands:
                                    filtered_products.insert(0, product)
                                elif fav_categories and product.category in fav_categories:
                                    filtered_products.insert(len([p for p in filtered_products if p.brand in fav_brands]), product)
                                else:
                                    filtered_products.append(product)
                            
                            if filtered_products:
                                products = filtered_products[:6]
                        
                        # Build response with products - Include FULL details to prevent hallucination
                        product_info = "\n\n**AVAILABLE PRODUCTS FROM OUR STORE:**\n"
                        for product in products:
                            product_info += f"\n• **{product.name}** by {product.brand}\n"
                            product_info += f"  💰 Price: ${product.price}\n"
                            product_info += f"  📁 Category: {product.category}\n"
                            product_info += f"  ⭐ Rating: {product.rating}/5 ({product.review_count} reviews)\n"
                            product_info += f"  📝 {product.description}\n"
                            if product.stock > 0:
                                product_info += f"  ✓ In Stock: {product.stock} available\n"
                            else:
                                product_info += f"  ✗ Out of Stock\n"
                        
                        product_info += "\n**IMPORTANT:** Only recommend products from this list. Do not mention any other products."
                        additional_context = product_info
                    else:
                        # No results found - be explicit
                        additional_context = "\n\n**SEARCH RESULT:** No products found matching your query in our inventory. Please suggest the user browse our categories or try different keywords."
                except Exception as e:
                    logger.error(f"Error searching products: {str(e)}")
                    additional_context = "\n\n**SEARCH ERROR:** Unable to search products. Please inform the user and suggest browsing the product catalog."
            
            # For general product questions, provide inventory context
            elif any(word in lower_msg for word in ['product', 'buy', 'purchase', 'price', 'cost', 'available', 'stock', 'laptop', 'phone', 'headphone', 'gaming', 'smart home', 'tablet', 'speaker']):
                try:
                    # Get random sample of products to provide context
                    all_products = Product.query.limit(20).all()
                    if all_products:
                        product_list = "\n\n**PRODUCTS IN OUR STORE:**\n"
                        for product in all_products[:10]:
                            product_list += f"• {product.name} by {product.brand} - ${product.price} ({product.category})\n"
                        product_list += "\n**Note:** Only discuss products from our actual inventory shown above."
                        additional_context = product_list
                except Exception as e:
                    logger.error(f"Error loading products: {str(e)}")

            # Generate AI response
            messages_to_send = [SystemMessage(content=system_prompt)]
            
            # Add chat history
            if chat_history:
                for hist_msg in chat_history:
                    if hist_msg.startswith("User:"):
                        messages_to_send.append(HumanMessage(content=hist_msg[6:]))
                    elif hist_msg.startswith("Assistant:"):
                        messages_to_send.append(AIMessage(content=hist_msg[11:]))
            
            # Add current user message with additional context
            current_message = user_message
            if additional_context:
                current_message += additional_context
            
            messages_to_send.append(HumanMessage(content=current_message))
            
            # Get AI response
            result = self.llm.invoke(messages_to_send)
            ai_response = result.content if hasattr(result, 'content') else str(result)
            
            # Store conversation in memory
            memory.add_user_message(user_message)
            memory.add_ai_message(ai_response)

            message_text = ai_response
            
            # Extract product names from text if no product_ids yet
            if not product_ids:
                product_names = self._extract_product_names_from_text(message_text)
                if product_names:
                    product_ids = [
                        p.id
                        for p in Product.query.filter(
                            Product.name.in_(product_names)
                        ).all()
                    ]

            ai_msg = Message(
                id=str(uuid.uuid4()),
                chat_session_id=session_id,
                content=message_text,
                is_bot=True,
                message_type="product" if product_ids else "text",
                products=product_ids,
            )
            db.session.add(ai_msg)
            db.session.commit()

            products = []
            if product_ids:
                products = [
                    Product.query.get(pid).to_dict()
                    for pid in product_ids
                    if Product.query.get(pid)
                ]

            return {
                "id": ai_msg.id,
                "content": message_text,
                "isBot": True,
                "timestamp": ai_msg.created_at.isoformat(),
                "products": products,
                "type": ai_msg.message_type,
            }

        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            error_msg = Message(
                id=str(uuid.uuid4()),
                chat_session_id=session_id,
                content="I'm sorry, I encountered an error. Please try again.",
                is_bot=True,
            )
            from app import db

            db.session.add(error_msg)
            db.session.commit()
            return {
                "id": error_msg.id,
                "content": error_msg.content,
                "isBot": True,
                "timestamp": error_msg.created_at.isoformat(),
                "products": [],
                "type": "text",
            }

    def _extract_product_ids_from_response(self, response: str) -> List[str]:
        """Extract product IDs from AI response (basic implementation)"""

        product_ids = []

        return product_ids

    def get_chat_history(
        self, session_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get chat history for a session"""
        try:
            messages = (
                Message.query.filter_by(chat_session_id=session_id)
                .order_by(Message.created_at.asc())
                .limit(limit)
                .all()
            )

            return [msg.to_dict(include_product_details=True) for msg in messages]

        except Exception as e:
            logger.error(f"Error getting chat history: {str(e)}")
            return []

    def clear_session_memory(self, session_id: str):
        """Clear memory for a specific session"""
        if session_id in self.memory_sessions:
            del self.memory_sessions[session_id]
