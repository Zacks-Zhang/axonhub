package pipeline

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/looplj/axonhub/llm"
	"github.com/looplj/axonhub/llm/httpclient"
)

// retryAfterError carries retry timing metadata from a raw upstream HTTP error
// without changing the classified error chain used by client response handling.
type retryAfterError struct {
	err        error
	retryAfter time.Duration
}

func (e *retryAfterError) Error() string {
	return e.err.Error()
}

func (e *retryAfterError) Unwrap() error {
	return e.err
}

func (p *pipeline) transformHTTPError(ctx context.Context, httpErr *httpclient.Error) error {
	responseErr := p.Outbound.TransformError(ctx, httpErr)
	retryAfter, ok := httpclient.ParseRetryAfter(httpErr)

	return wrapUpstreamErrorWithRetryAfter(responseErr, retryAfter, ok)
}

func wrapUpstreamErrorWithRetryAfter(err error, retryAfter time.Duration, ok bool) error {
	wrapped := WrapUpstreamError(err)
	if wrapped == nil || !ok {
		return wrapped
	}

	return &retryAfterError{
		err:        wrapped,
		retryAfter: retryAfter,
	}
}

func retryAfterFromError(err error) (time.Duration, bool) {
	if err == nil {
		return 0, false
	}

	var retryErr *retryAfterError
	if errors.As(err, &retryErr) {
		return retryErr.retryAfter, true
	}

	if retryAfter, ok := httpclient.ParseRetryAfter(err); ok {
		return retryAfter, true
	}

	// Some executors return an already-classified ResponseError for 429s, which
	// no longer carries the raw response headers.
	var responseErr *llm.ResponseError
	if errors.As(err, &responseErr) && responseErr.StatusCode == http.StatusTooManyRequests {
		return httpclient.DefaultRetryAfterSeconds * time.Second, true
	}

	return 0, false
}

func (p *pipeline) retryDelayForAttempt(err error, sameChannelRetry bool) time.Duration {
	delay := p.retryDelay
	if !sameChannelRetry {
		return delay
	}

	if retryAfter, ok := retryAfterFromError(err); ok && retryAfter > delay {
		return retryAfter
	}

	return delay
}

func waitForRetry(ctx context.Context, delay time.Duration) bool {
	if delay <= 0 {
		return true
	}

	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) <= delay {
		return false
	}

	timer := time.NewTimer(delay)
	defer timer.Stop()

	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}
