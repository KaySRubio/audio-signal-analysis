# Object-oriented programming in python
# to run, cd into the folder, then run python python_oop.py in terminal

from typing import Final

class Person:
  # class (static) properties
  species = "Human"

  COUNTRY: Final = "USA" # final AND enforced by method below

  # constructor with instance properties
  def __init__(self, name: str, age: int, ssn):
    self.name = name
    # make private with double underscores
    self.__age = age
    self.ssn: Final = ssn # should only be assigned once per obj

  # instance method that can update a property
  def celebrateBirthday(self):
    self.__age += 1
    print("Happy birthday! new age: ", self.__age)

  # get method to access private property
  def get_age(self):
    return self.__age

  # instance method you can call like an attribute
  @property
  def info(self):
    return f"name: {self.name}, age: {self.__age}"
    # can call now by using person1.info without parentheses
  
  # set method to update private property
  def set_age(self, age):
    if age > 0:
      self.__age = age
    else:
      print("Age must be positive")
      

  # class/static method
  @staticmethod
  def show_species():
    print(Person.species)



  # private methods also start with __ and can only 
  # be used in the class

# create an object by calling constructor
person1 = Person(name = 'Kay', age = 38, ssn = 123456789)

# Update an instance property
person1.name = "Judy"

# access a public instance property
#print(person1.name)

# delete an instance property
#del person1.age

# add a new property on the object that doesn't exist in the class
# person1.city = "Software Engineer" # --> VSCode won't let me

# access a class (static) property or method
print(Person.species)
print(person1.species) # either works
print(Person.show_species())

person1.celebrateBirthday()

# Subclass (child class)
class Student(Person):
  # pass # use this for an empty class that only inherits
  
  # add constructor
  # must list all vars from parent and child as args to constructor
  def __init__(self, name, age, ssn, graduation_year):
    # call parent constructor
    super().__init__(name, age, ssn)
    self.graduation_year = graduation_year

'''
Differences from java:
 - "this" in java is "self" in python
 - static variables are called class variables
   and just need to be defined outside the constructor
 - instance variables are defined in the constructor
 - Python has "magic methods" whose names start/end with 
   double underscores. In addition to init, there's also
   __str__() which runs when the object is printed
   so it will print out useful info rather than the memory
   address. you can override them if you want
   __eq__() runs when you do print(obj1 == obj2) so instead
   of comparing memory, it compares values of their properties
 - make properties and methods private via __ for data protection, validation
  and control
   
'''

# import abstract base classes module (ABC)
from abc import ABC, abstractmethod
class Animal(ABC):

  @abstractmethod
  def animal_sound(self):
    pass

  def sleep(self, num_of_snores):
    for i in range(num_of_snores):
      print('z')

class Bird(Animal):
  def animal_sound(self):
    print("chirp")

bird1 = Bird()
bird1.sleep(2)

# Python doesn't have interfaces so use one of these:
# duck typing
# abstract base class (ABC)
# protocols (static/structural interfaces)

# duck typing is an informal interface
class Dog:
    def speak(self):
        return "Woof!"

class Cat:
    def speak(self):
        return "Meow!"

# This function expects an "interface" that has a speak method
def make_animal_speak(animal):
    print(animal.speak())

make_animal_speak(Dog())  # Works
make_animal_speak(Cat())  # Works

# Keyword arguments in the constructor are recommended
# when there's lots of args, or args of the same type
class Vehicle:
  # constructor with instance properties using keyword args and defaults
  def __init__(self, *, type: str, year: int = 1900):
    self.type = type
    self.year = year

# now must create obj using keyword args
car1 = Vehicle(type = "Honda")
car1 = Vehicle(year=2012, type = "Toyota")