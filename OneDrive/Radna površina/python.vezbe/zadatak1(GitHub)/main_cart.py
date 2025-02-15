from cart import Cart

cart = Cart()
cart.add_to_cart(product1)
cart.add_to_cart(product2)

print(cart.display_cart())
print(f"Total Cart Value: {cart.total_cart_value()}")