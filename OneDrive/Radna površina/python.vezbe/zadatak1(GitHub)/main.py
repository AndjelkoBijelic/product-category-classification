from product import Product
from manager import ProductManager

manager = ProductManager()
product1 = Product("Proizvod 1", 10.0, 5)
product2 = Product("Proizvod 2", 20.0, 3)
product3 = Product("Proizvod 3", 15.0, 8)

manager.add_product(product1)
manager.add_product(product2)
manager.add_product(product3)

print(manager.display_products())
print(f"Total Inventory Value: {manager.total_inventory_value()}")