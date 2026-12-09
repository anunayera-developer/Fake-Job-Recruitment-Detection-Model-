function bindRouteTransitions() {
  document.querySelectorAll('a[data-transition]').forEach(link => {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || link.target === '_blank') return;
      event.preventDefault();
      document.body.classList.add('is-leaving');
      window.setTimeout(() => { window.location.href = link.href; }, 150);
    });
  });
}

async function submitJson(path, payload) {
  const response = await fetch(path, {
    method: 'POST',
    credentials: 'same-origin',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || data.message || 'The request could not be completed.');
  return data;
}

function showMessage(element, message, isError = false) {
  element.textContent = message;
  element.classList.toggle('error', isError);
}

bindRouteTransitions();

const loginForm = document.querySelector('#login-form');
if (loginForm) {
  loginForm.addEventListener('submit', async event => {
    event.preventDefault();
    const button = loginForm.querySelector('button[type="submit"]');
    const message = document.querySelector('#login-message');
    button.disabled = true;
    showMessage(message, 'Signing in…');
    try {
      const form = new FormData(loginForm);
      await submitJson('/api/auth/login', {email: form.get('email'), password: form.get('password')});
      document.body.classList.add('is-leaving');
      window.setTimeout(() => { window.location.href = '/'; }, 180);
    } catch (error) {
      showMessage(message, error.message, true);
      button.disabled = false;
    }
  });
}

const signupForm = document.querySelector('#signup-form');
if (signupForm) {
  signupForm.addEventListener('submit', async event => {
    event.preventDefault();
    const button = signupForm.querySelector('button[type="submit"]');
    const message = document.querySelector('#signup-message');
    button.disabled = true;
    showMessage(message, 'Creating your account…');
    try {
      const form = new FormData(signupForm);
      await submitJson('/api/auth/register', {
        full_name: form.get('full_name'), email: form.get('email'), password: form.get('password'),
      });
      document.body.classList.add('is-leaving');
      window.setTimeout(() => { window.location.href = '/'; }, 180);
    } catch (error) {
      showMessage(message, error.message, true);
      button.disabled = false;
    }
  });
}

const resetRequestForm = document.querySelector('#reset-request-form');
if (resetRequestForm) {
  resetRequestForm.addEventListener('submit', async event => {
    event.preventDefault();
    const message = document.querySelector('#reset-request-message');
    try {
      const form = new FormData(resetRequestForm);
      const result = await submitJson('/api/auth/forgot-password', {email: form.get('email')});
      showMessage(message, result.message);
      document.querySelector('#reset-password-form').hidden = false;
      if (result.development_reset_token) document.querySelector('#reset-token').value = result.development_reset_token;
    } catch (error) {
      showMessage(message, error.message, true);
    }
  });
}

const resetPasswordForm = document.querySelector('#reset-password-form');
if (resetPasswordForm) {
  resetPasswordForm.addEventListener('submit', async event => {
    event.preventDefault();
    const message = document.querySelector('#reset-password-message');
    try {
      const form = new FormData(resetPasswordForm);
      await submitJson('/api/auth/reset-password', {token: form.get('token'), password: form.get('password')});
      showMessage(message, 'Password updated. You can now sign in.');
      resetPasswordForm.reset();
    } catch (error) {
      showMessage(message, error.message, true);
    }
  });
}