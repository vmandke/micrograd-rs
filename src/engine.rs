use std::{
    cell::RefCell,
    fmt,
    ops::{Add, Div, Mul, Sub},
    rc::Rc,
};

#[derive(Debug, Clone)]
pub enum Operation {
    Add,
    Sub,
    Mul,
    Div,
    Exp,
    Pow,
    Tanh,
}

pub struct Inner {
    // the actual value stored in this node
    pub data: f64,
    // the gradient of this node with respect Loss function
    // Defined by the last node in the computational graph
    pub grad: f64,
    // the parents of this node in the computational graph
    pub parents: Vec<Value>,
    // Leaf nodes have no operations.
    pub op: Option<Operation>,

    pub _backward: Option<Rc<dyn Fn(&Value)>>,
}

impl fmt::Debug for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Inner")
            .field("data", &self.data)
            .field("grad", &self.grad)
            .field("op", &self.op)
            .finish()
    }
}

// This makes Value a tuple struct
// let v = Value::...
// v.0 is the Rc<RefCell<Inner>>
#[derive(Debug, Clone)]
pub struct Value(pub Rc<RefCell<Inner>>);

impl Value {
    pub fn new(data: f64) -> Self {
        Value(Rc::new(RefCell::new(Inner {
            data,
            parents: Vec::new(),
            op: None,
            grad: 0.0,
            _backward: None,
        })))
    }

    fn from_unary_op(data: f64, input: &Value, op: Operation) -> Value {
        Value(Rc::new(RefCell::new(Inner {
            data,
            parents: vec![input.clone()],
            op: Some(op),
            grad: 0.0,
            _backward: None,
        })))
    }

    pub fn exp(&self) -> Value {
        let output = Value::from_unary_op(self.0.borrow().data.exp(), self, Operation::Exp);
        let input = self.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            let out_data = output.0.borrow().data;
            // d/dx e^x = e^x; so we can use the output data which is e^x
            // chain rule: dL/dx = dL/dy * dy/dx = grad * out_data
            input.0.borrow_mut().grad += out_data * grad;
        }));
        output
    }

    pub fn pow(&self, n: f64) -> Value {
        let output = Value::from_unary_op(self.0.borrow().data.powf(n), self, Operation::Pow);
        let input = self.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            let x = input.0.borrow().data;
            // d/dx x^n = n * x^(n-1)
            // chain rule: dL/dx = dL/dy * dy/dx = grad * n * x^(n-1)
            input.0.borrow_mut().grad += n * x.powf(n - 1.0) * grad;
        }));
        output
    }

    pub fn tanh(&self) -> Value {
        // tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
        let e2x = (self * &Value::new(2.0)).exp();
        let num = &e2x - &Value::new(1.0);
        let den = &e2x + &Value::new(1.0);
        &num / &den
    }

    fn from_op(data: f64, lhs: &Value, rhs: &Value, op: Operation) -> Value {
        Value(Rc::new(RefCell::new(Inner {
            data,
            parents: vec![lhs.clone(), rhs.clone()],
            op: Some(op),
            grad: 0.0,
            _backward: None,
        })))
    }

    pub fn backward(&self) {
        let mut topo: Vec<Value> = Vec::new();
        let mut visited: std::collections::HashSet<*const RefCell<Inner>> =
            std::collections::HashSet::new();

        // First collect the nodes in topological order using DFS
        fn build_topo(
            v: &Value,
            topo: &mut Vec<Value>,
            visited: &mut std::collections::HashSet<*const RefCell<Inner>>,
        ) {
            if visited.insert(Rc::as_ptr(&v.0)) {
                for parent in &v.0.borrow().parents {
                    build_topo(parent, topo, visited);
                }
                // Ensure all parents are visited before pushing the current node to topo
                topo.push(v.clone());
            }
        }
        // Build the topological order of the nodes in the computational graph
        build_topo(self, &mut topo, &mut visited);

        // Starting from the output node; update the gradients
        self.0.borrow_mut().grad = 1.0;
        for node in topo.iter().rev() {
            if let Some(backward_fn) = node.0.borrow()._backward.clone() {
                // This backward_fn is a closure that captures the updates the gradients of parents
                // Assumed node's gradient is already set by the previous backward_fn in the loop
                backward_fn(node);
            }
        }
    }
}

impl<'a, 'b> Add<&'b Value> for &'a Value {
    type Output = Value;

    fn add(self, other: &'b Value) -> Value {
        let output = Value::from_op(
            self.0.borrow().data + other.0.borrow().data,
            self,
            other,
            Operation::Add,
        );
        let lhs = self.clone();
        let rhs = other.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            lhs.0.borrow_mut().grad += grad;
            rhs.0.borrow_mut().grad += grad;
        }));
        output
    }
}

impl<'a, 'b> Sub<&'b Value> for &'a Value {
    type Output = Value;

    fn sub(self, rhs: &'b Value) -> Value {
        let output = Value::from_op(
            self.0.borrow().data - rhs.0.borrow().data,
            self,
            rhs,
            Operation::Sub,
        );
        let lhs = self.clone();
        let rhs = rhs.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            lhs.0.borrow_mut().grad += grad;
            rhs.0.borrow_mut().grad -= grad;
        }));
        output
    }
}

impl<'a, 'b> Mul<&'b Value> for &'a Value {
    type Output = Value;

    fn mul(self, rhs: &'b Value) -> Value {
        let output = Value::from_op(
            self.0.borrow().data * rhs.0.borrow().data,
            self,
            rhs,
            Operation::Mul,
        );
        let lhs = self.clone();
        let rhs = rhs.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            lhs.0.borrow_mut().grad += grad * rhs.0.borrow().data;
            rhs.0.borrow_mut().grad += grad * lhs.0.borrow().data;
        }));
        output
    }
}

impl<'a, 'b> Div<&'b Value> for &'a Value {
    type Output = Value;

    fn div(self, rhs: &'b Value) -> Value {
        let output = Value::from_op(
            self.0.borrow().data / rhs.0.borrow().data,
            self,
            rhs,
            Operation::Div,
        );
        let lhs = self.clone();
        let rhs = rhs.clone();
        output.0.borrow_mut()._backward = Some(Rc::new(move |output: &Value| {
            let grad = output.0.borrow().grad;
            let lhs_data = lhs.0.borrow().data;
            let rhs_data = rhs.0.borrow().data;
            lhs.0.borrow_mut().grad += grad / rhs_data;
            rhs.0.borrow_mut().grad += grad * (-lhs_data / (rhs_data * rhs_data));
        }));
        output
    }
}
